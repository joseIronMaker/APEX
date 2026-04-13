#!/usr/bin/env python3
"""
unet_model_v4.py — U-Net v4 for thin-line BEV lane segmentation.

Changes over v3:
  1. CoordConv at input — explicit x,y spatial prior for BEV
  2. Coordinate Attention on skip connections (dec4, dec3, dec2)
  3. MSCA strip-conv blocks (SegNeXt-style) replacing dec3/dec2 DoubleConv
  4. DropBlock (structured dropout) in bottleneck + dec4
  5. Auxiliary distance-transform regression head (training only)

Shared by V4 and V4.1 — same architecture (1.99M params, 1.988M inference).
The only difference between V4 and V4.1 is the loss weights used during
training (see train_unet_v4.py). Trained weights are in:
  V4:   output/unet_v4_best.pth         (FT=0.4, clDice=0.2)
  V4.1: output_v41/unet_v4_best.pth     (FT=0.5, clDice=0.1, recommended)

Inference output is identical to v3 (1 tensor: 3x128x128), so the ONNX is
drop-in compatible with unet_inference_node.py. The distance head is
inactive in eval mode and gets pruned by the ONNX exporter.

Input:  1x128x128 (grayscale bird-eye)
Output: 3x128x128 (background, left_line, right_line)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordDoubleConv(nn.Module):
    # First conv receives x,y coord channels concatenated to the input so the
    # encoder sees absolute position from the start. In BEV this is a strong
    # prior (left lane lives in left columns, etc.).
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b, _, h, w = x.shape
        yy = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype)
        xx = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        coord = torch.stack([gx, gy]).unsqueeze(0).expand(b, -1, -1, -1)
        return self.conv(torch.cat([x, coord], dim=1))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.W_gate = nn.Conv2d(gate_ch, inter_ch, 1, bias=False)
        self.W_skip = nn.Conv2d(skip_ch, inter_ch, 1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        attn = self.psi(self.relu(g + s))
        return skip * attn


class CoordAttention(nn.Module):
    # Hou et al. 2021. Splits attention along H and W axes via 1D pools.
    # Near-zero cost, strong direction-aware prior — ideal for BEV lanes.
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, 1, bias=False)
        self.conv_w = nn.Conv2d(mid, channels, 1, bias=False)

    def forward(self, x):
        _, _, h, w = x.shape
        ph = self.pool_h(x)                            # (B, C, H, 1)
        pw = self.pool_w(x).permute(0, 1, 3, 2)        # (B, C, W, 1)
        y = torch.cat([ph, pw], dim=2)                  # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))           # (B, mid, H+W, 1)
        ph, pw = torch.split(y, [h, w], dim=2)
        pw = pw.permute(0, 1, 3, 2)                    # (B, mid, 1, W)
        ah = torch.sigmoid(self.conv_h(ph))             # (B, C, H, 1)
        aw = torch.sigmoid(self.conv_w(pw))             # (B, C, 1, W)
        return x * ah * aw


class MSCA(nn.Module):
    # Multi-Scale Convolutional Attention from SegNeXt (Guo et al. NeurIPS 2022).
    # Parallel strip-conv branches at scales 7/11/21 — depthwise, so cost is
    # linear in channels. Captures elongated structures (lane lines) at
    # multiple lengths.
    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)

        self.dw_7_h = nn.Conv2d(channels, channels, (1, 7),  padding=(0, 3),  groups=channels, bias=False)
        self.dw_7_v = nn.Conv2d(channels, channels, (7, 1),  padding=(3, 0),  groups=channels, bias=False)

        self.dw_11_h = nn.Conv2d(channels, channels, (1, 11), padding=(0, 5),  groups=channels, bias=False)
        self.dw_11_v = nn.Conv2d(channels, channels, (11, 1), padding=(5, 0),  groups=channels, bias=False)

        self.dw_21_h = nn.Conv2d(channels, channels, (1, 21), padding=(0, 10), groups=channels, bias=False)
        self.dw_21_v = nn.Conv2d(channels, channels, (21, 1), padding=(10, 0), groups=channels, bias=False)

        self.mix = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        u = x
        attn = self.dw(x)
        a7  = self.dw_7_v (self.dw_7_h (attn))
        a11 = self.dw_11_v(self.dw_11_h(attn))
        a21 = self.dw_21_v(self.dw_21_h(attn))
        attn = self.mix(attn + a7 + a11 + a21)
        return u * attn


class MSCABlock(nn.Module):
    # Drop-in replacement for DoubleConv: two 3x3 convs with an MSCA in
    # the middle that self-modulates the feature map with strip-conv attention.
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.msca = MSCA(out_ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.msca(x)
        x = self.conv2(x)
        return x


class DropBlock2d(nn.Module):
    # Ghiasi et al. 2018. Drops contiguous block_size x block_size regions
    # instead of isolated pixels. Strictly better than Dropout2d for conv
    # nets with BN — a dropped pixel is easily compensated by its neighbors
    # under BN, but a dropped block cannot be. Eval is a no-op, so zero
    # inference cost.
    def __init__(self, drop_prob=0.1, block_size=3):
        super().__init__()
        self.drop_prob = drop_prob
        self.block_size = block_size

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        b, c, h, w = x.shape
        bs = self.block_size
        # Valid seed area (so expanded blocks stay inside the map)
        valid_h = max(1, h - bs + 1)
        valid_w = max(1, w - bs + 1)
        gamma = self.drop_prob / (bs * bs) * (h * w) / (valid_h * valid_w)
        mask = (torch.rand(b, c, h, w, device=x.device, dtype=x.dtype) < gamma).float()
        mask = F.max_pool2d(mask, kernel_size=bs, stride=1, padding=bs // 2)
        mask = 1.0 - mask
        # Normalize so expected activation magnitude is preserved
        norm = mask.numel() / (mask.sum().clamp(min=1.0))
        return x * mask * norm


class LaneUNetV4(nn.Module):
    def __init__(self, in_channels=1, num_classes=3,
                 drop_prob_bottleneck=0.10, drop_prob_dec4=0.05):
        super().__init__()
        # Encoder — CoordConv only at the first block (enough to propagate)
        self.enc1 = CoordDoubleConv(in_channels, 16)   # 128
        self.enc2 = DoubleConv(16, 32)                  # 64
        self.enc3 = DoubleConv(32, 64)                  # 32
        self.enc4 = DoubleConv(64, 128)                 # 16

        self.pool = nn.MaxPool2d(2)

        # Structured regularization — bottleneck heaviest, dec4 lighter
        self.drop_bottleneck = DropBlock2d(drop_prob_bottleneck, block_size=3)
        self.drop_dec4       = DropBlock2d(drop_prob_dec4,       block_size=3)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)          # 8x8

        # Decoder — attention gates, coordinate attention, MSCA at fine levels
        self.up4  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.ag4  = AttentionGate(128, 128, 64)         # 16x16
        self.ca4  = CoordAttention(128)
        self.dec4 = DoubleConv(256, 128)

        self.up3  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.ag3  = AttentionGate(64, 64, 32)           # 32x32
        self.ca3  = CoordAttention(64)
        self.dec3 = MSCABlock(128, 64)

        self.up2  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.ag2  = AttentionGate(32, 32, 16)           # 64x64
        self.ca2  = CoordAttention(32)
        self.dec2 = MSCABlock(64, 32)

        self.up1  = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        # Main head
        self.out_conv = nn.Conv2d(16, num_classes, 1)

        # Deep supervision heads (training only)
        self.ds3 = nn.Conv2d(64, num_classes, 1)
        self.ds2 = nn.Conv2d(32, num_classes, 1)

        # Aux distance-transform head (training only; pruned by ONNX in eval)
        self.dist_head = nn.Sequential(
            nn.Conv2d(16, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        e1 = self.enc1(x)                   # 128x128
        e2 = self.enc2(self.pool(e1))       # 64x64
        e3 = self.enc3(self.pool(e2))       # 32x32
        e4 = self.enc4(self.pool(e3))       # 16x16

        b = self.drop_bottleneck(self.bottleneck(self.pool(e4)))  # 8x8

        up4 = self.up4(b)
        s4  = self.ca4(self.ag4(up4, e4))
        d4  = self.drop_dec4(self.dec4(torch.cat([up4, s4], dim=1)))

        up3 = self.up3(d4)
        s3  = self.ca3(self.ag3(up3, e3))
        d3  = self.dec3(torch.cat([up3, s3], dim=1))

        up2 = self.up2(d3)
        s2  = self.ca2(self.ag2(up2, e2))
        d2  = self.dec2(torch.cat([up2, s2], dim=1))

        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        out = self.out_conv(d1)

        if self.training:
            ds3_out = F.interpolate(self.ds3(d3), size=x.shape[2:],
                                    mode='bilinear', align_corners=False)
            ds2_out = F.interpolate(self.ds2(d2), size=x.shape[2:],
                                    mode='bilinear', align_corners=False)
            dist_out = self.dist_head(d1)
            return out, ds3_out, ds2_out, dist_out

        return out


if __name__ == '__main__':
    model = LaneUNetV4()
    x = torch.randn(2, 1, 128, 128)

    model.train()
    outs = model(x)
    print(f'Training outputs: {len(outs)} tensors')
    for i, o in enumerate(outs):
        print(f'  out[{i}]: {tuple(o.shape)}')

    model.eval()
    y = model(x)
    print(f'\nInference output: {tuple(y.shape)}')

    params_total = sum(p.numel() for p in model.parameters())
    params_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_dist  = sum(p.numel() for p in model.dist_head.parameters())
    print(f'\nParams total:    {params_total:,} ({params_total/1e6:.2f}M)')
    print(f'Params trainable:{params_train:,}')
    print(f'Params dist head:{params_dist:,} (training-only, pruned at ONNX)')
    print(f'Params inference:{params_total - params_dist:,} ({(params_total-params_dist)/1e6:.2f}M)')
