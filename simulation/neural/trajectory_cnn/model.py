"""
model.py — CNN generadora de trayectoria: codificador de la U-Net v4.1 del robot +
cabeza de regresión.

  entrada 1×128×128 (vista de pájaro, L + CLAHE)
    → enc1…enc4 + bottleneck de LaneUNetV4 (transferencia de aprendizaje), 256×8×8
    → conv 1×1 (64) → aplanado 4096 → FC 256 → FC 3N
    → N=10 puntos (x_i, y_i) en m (marco del vehículo) y log σ_i (confianza)

Los puntos se predicen como residuo sobre el carril recto: p_i = (s_i, 0) + Δ_i.
"""
import os
import sys

import torch
import torch.nn as nn

UNET_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         '..', '..', '..', 'unet_training', 'models', 'v4'))
UNET_WEIGHTS = os.path.join(UNET_DIR, 'output_v41', 'unet_v4_best.pth')
sys.path.insert(0, UNET_DIR)
from unet_model_v4 import LaneUNetV4  # noqa: E402

ENC_KEYS = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck')


def load_unet(path=UNET_WEIGHTS, device='cpu'):
    net = LaneUNetV4()
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck.get('model_state_dict', ck.get('state_dict', ck)) if isinstance(ck, dict) else ck
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError('pesos de U-Net incompletos: %s' % missing[:5])
    return net


class TrajectoryCNN(nn.Module):
    def __init__(self, s_traj, pretrained=True, freeze_encoder=False):
        super().__init__()
        unet = load_unet() if pretrained else LaneUNetV4()
        self.enc1, self.enc2, self.enc3, self.enc4 = unet.enc1, unet.enc2, unet.enc3, unet.enc4
        self.bottleneck, self.pool = unet.bottleneck, nn.MaxPool2d(2)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for k in ENC_KEYS:
                for p in getattr(self, k).parameters():
                    p.requires_grad = False
        n = len(s_traj)
        self.n = n
        self.head = nn.Sequential(
            nn.Conv2d(256, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 8 * 8, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Linear(256, 3 * n))
        prior = torch.zeros(n, 2)
        prior[:, 0] = torch.as_tensor(s_traj, dtype=torch.float32)
        self.register_buffer('prior', prior)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:          # BatchNorm del codificador congelado
            for k in ENC_KEYS:
                getattr(self, k).eval()
        return self

    def features(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        return self.bottleneck(self.pool(e4))

    def forward(self, x):
        o = self.head(self.features(x))
        pts = self.prior + 0.5 * o[:, :2 * self.n].view(-1, self.n, 2)
        log_sigma = o[:, 2 * self.n:].clamp(-6, 2) - 3.0       # σ inicial ≈ 5 cm
        return pts, log_sigma


def count_params(m, trainable=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable))
