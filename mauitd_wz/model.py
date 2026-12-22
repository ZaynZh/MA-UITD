"""Shared position and distance features in physical agent order."""
import math

import torch
from torch import nn

VARIANT = "wz_neck_point_p1_p2_additive_shared_position_phi_arrival_separate_psi_itd_v1"


def mlp(inputs, first, second, outputs):
    return nn.Sequential(
        nn.Linear(inputs, first), nn.LeakyReLU(.01), nn.Dropout(.3),
        nn.Linear(first, second), nn.LeakyReLU(.01), nn.Dropout(.3),
        nn.Linear(second, outputs),
    )


def distance(p1, p2):
    return torch.linalg.vector_norm(p1 - p2, dim=-1, keepdim=True)


class Phi(nn.Module):
    def __init__(self):
        super().__init__()
        # Both names occur in the archived state dict and share parameters.
        self.p1 = self.p2 = mlp(2, 128, 64, 8)
        self.distance = mlp(1, 64, 32, 4)

    def forward(self, p1, p2):
        return torch.cat((self.p1(p1), self.p2(p2), self.distance(distance(p1, p2))), -1)


class Psi(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)
        self.network = mlp(7, 256, 128, 20)

    def forward(self, p1, p2, action):
        scaled = 2 * (action - self.action_low) / (self.action_high - self.action_low) - 1
        return self.network(torch.cat((p1, p2, distance(p1, p2), scaled), -1))


class WZITD(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        self.register_buffer("action_low", torch.as_tensor(low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high, dtype=torch.float32))
        self.phi = Phi()
        self.weights = nn.Parameter(torch.randn(2, 20) / math.sqrt(20))
        self.successors = nn.ModuleList(Psi(self.action_low, self.action_high) for _ in range(2))

    def q(self, p1, p2, action, agent):
        return self.successors[agent](p1, p2, action) @ self.weights[agent]

    def rewards(self, p1, p2):
        return self.phi(p1, p2) @ self.weights.T

    def components(self, p1, p2):
        blocks = self.phi(p1, p2).split((8, 8, 4), -1)
        weights = self.weights.split((8, 8, 4), -1)
        return torch.stack([x @ w.T for x, w in zip(blocks, weights)], -1)


def load_checkpoint(path, device="cpu"):
    """Load a trusted paper checkpoint or a checkpoint from this prototype."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["model_variant"] != VARIANT:
        raise ValueError("Expected shared position and distance Phi")
    state = saved["model_state_dict"]
    model = WZITD(state["action_low"], state["action_high"])
    model.load_state_dict(state)
    return model.to(device).eval()
