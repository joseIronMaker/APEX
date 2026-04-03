#!/usr/bin/env python3
"""
unet_model_v3.py — U-Net v3 for thin-line segmentation on Jetson Nano.

Changes over v2:
  1. Attention Gates at 3 decoder levels (16x16, 32x32, 64x64)
  2. Dropout2d ONLY at bottleneck (not on skip connections — preserves thin lines)

Same channel sizes as v2, minimal param increase (~2k from extra AGs).

Input:  1x128x128 (grayscale bird-eye)
Output: 3x128x128 (background, left_line, right_line)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        attn = self.relu(g + s)
        attn = self.psi(attn)
        return skip * attn


class LaneUNetV3(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, drop_rate=0.3):
        super().__init__()
        # Encoder (same as v2)
        self.enc1 = DoubleConv(in_channels, 16)   # 128x128
        self.enc2 = DoubleConv(16, 32)             # 64x64
        self.enc3 = DoubleConv(32, 64)             # 32x32
        self.enc4 = DoubleConv(64, 128)            # 16x16

        self.pool = nn.MaxPool2d(2)

        # Dropout ONLY at bottleneck — heaviest layer, most memorization risk
        # NOT on encoder outputs: skip connections must preserve thin line signals
        # Disabled at eval() → zero inference cost
        self.drop_bottleneck = nn.Dropout2d(drop_rate)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)     # 8x8

        # Decoder — attention gates at 3 levels (vs 1 in v2)
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.ag4 = AttentionGate(128, 128, 64)     # 16x16
        self.dec4 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.ag3 = AttentionGate(64, 64, 32)       # 32x32 — NEW
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.ag2 = AttentionGate(32, 32, 16)       # 64x64 — NEW (most valuable)
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        # Output head
        self.out_conv = nn.Conv2d(16, num_classes, 1)

        # Deep supervision heads (training only)
        self.ds3 = nn.Conv2d(64, num_classes, 1)
        self.ds2 = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        # Encoder — NO dropout on outputs (preserve skip connections)
        e1 = self.enc1(x)                # 128x128
        e2 = self.enc2(self.pool(e1))    # 64x64
        e3 = self.enc3(self.pool(e2))    # 32x32
        e4 = self.enc4(self.pool(e3))    # 16x16

        # Bottleneck — dropout HERE (most parameters, most memorization)
        b = self.drop_bottleneck(self.bottleneck(self.pool(e4)))  # 8x8

        # Decoder with attention gates at 3 levels
        up4 = self.up4(b)
        d4 = self.dec4(torch.cat([up4, self.ag4(up4, e4)], dim=1))

        up3 = self.up3(d4)
        d3 = self.dec3(torch.cat([up3, self.ag3(up3, e3)], dim=1))

        up2 = self.up2(d3)
        d2 = self.dec2(torch.cat([up2, self.ag2(up2, e2)], dim=1))

        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        out = self.out_conv(d1)

        if self.training:
            ds3_out = F.interpolate(self.ds3(d3), size=x.shape[2:],
                                    mode='bilinear', align_corners=False)
            ds2_out = F.interpolate(self.ds2(d2), size=x.shape[2:],
                                    mode='bilinear', align_corners=False)
            return out, ds3_out, ds2_out

        return out


if __name__ == '__main__':
    model = LaneUNetV3()
    x = torch.randn(1, 1, 128, 128)

    model.train()
    outputs = model(x)
    print(f'Training outputs: {len(outputs)} tensors')
    for i, o in enumerate(outputs):
        print(f'  out[{i}]: {o.shape}')

    model.eval()
    y = model(x)
    print(f'\nInference output: {y.shape}')

    params = sum(p.numel() for p in model.parameters())
    print(f'Params: {params:,} ({params/1e6:.1f}M)')
