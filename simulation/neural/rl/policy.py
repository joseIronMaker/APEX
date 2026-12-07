"""
policy.py — Política actor-crítico (perceptrones multicapa) del controlador neuronal.

Entrada: observación de 25 valores (trayectoria local de 10 puntos, v, ψ̇, acción anterior
y velocidad máxima pedida, ya normalizados por env.make_obs). Salida: acción
a = (a_δ, a_v) ∈ [−1, 1]² (media de una gaussiana con desviación aprendida).
"""
import torch
import torch.nn as nn


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim=2, hidden=128, log_std=-1.6):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden)
        self.critic = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std)))

    def mean(self, obs):
        return torch.tanh(self.actor(obs))

    def dist(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std.clamp(-3.5, 0.5).exp())

    def value(self, obs):
        return self.critic(obs)[:, 0]


def load_policy(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    pi = ActorCritic(ck['obs_dim']).to(device)
    pi.load_state_dict(ck['model'])
    pi.eval()
    return pi
