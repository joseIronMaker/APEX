#!/usr/bin/env python3
"""
unet_model.py — Lightweight U-Net for bird-eye lane segmentation.

Input:  1x128x128 (grayscale bird-eye)
Output: 3x128x128 (background, left_line, right_line)

~1.9M params, <5ms on Jetson Orin Nano with TensorRT FP16.
"""

import torch
import torch.nn as nn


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


class LaneUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=3):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec4 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = DoubleConv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        # Output
        self.out_conv = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)          # 128x128
        e2 = self.enc2(self.pool(e1))  # 64x64
        e3 = self.enc3(self.pool(e2))  # 32x32
        e4 = self.enc4(self.pool(e3))  # 16x16

        # Bottleneck
        b = self.bottleneck(self.pool(e4))  # 8x8

        # Decoder
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)


if __name__ == '__main__':
    model = LaneUNet()
    x = torch.randn(1, 1, 128, 128)
    y = model(x)
    params = sum(p.numel() for p in model.parameters())
    print(f'Input:  {x.shape}')
    print(f'Output: {y.shape}')
    print(f'Params: {params:,} ({params/1e6:.1f}M)')
