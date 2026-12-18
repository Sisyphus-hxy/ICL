"""Small action autoencoder and a shared per-token residual transfer operator."""

import torch
from torch import nn
import torch.nn.functional as F


def interpolate(x, size):
    return F.interpolate(x, size=size, mode="linear", align_corners=True)


class BehaviorEncoder(nn.Module):
    def __init__(self, tokens=16):
        super().__init__()
        self.tokens = tokens
        self.features = nn.Sequential(
            nn.Conv1d(11, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 8, 5, padding=2)
        )

    def forward(self, x):
        h = self.features(x.transpose(1, 2))
        return F.adaptive_avg_pool1d(h, self.tokens).transpose(1, 2)


class TransferMLP(nn.Module):
    """The very same two linear layers operate on raw samples or latent tokens."""

    def __init__(self, k_obj):
        super().__init__()
        self.k = k_obj
        self.net = nn.Sequential(nn.Linear(8 + 1 + 17 * k_obj, 32), nn.GELU(), nn.Linear(32, 8))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, gd, gq):
        geom = torch.cat([gd, gq, (gq - gd)[:, : 3 * self.k]], dim=-1)
        phase = torch.linspace(0, 1, z.shape[1], device=z.device)
        cond = torch.cat(
            [
                z,
                phase[None, :, None].expand(len(z), -1, 1),
                geom[:, None, :].expand(-1, z.shape[1], -1),
            ],
            dim=-1,
        )
        return z + self.net(cond)


class ActionDecoder(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.steps = steps
        self.head = nn.Sequential(
            nn.Conv1d(8, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 8, 5, padding=2)
        )

    def forward(self, z):
        return self.head(interpolate(z.transpose(1, 2), self.steps)).transpose(1, 2)


class E1Model(nn.Module):
    def __init__(self, method, k_obj, steps, tokens=16):
        super().__init__()
        self.method = method
        if method != "raw":
            self.encoder = BehaviorEncoder(tokens)
            self.decoder = ActionDecoder(steps)
        if method != "ae":
            self.transfer = TransferMLP(k_obj)

    def forward(self, x, donor_geometry, query_geometry=None):
        z = self.encode(x)
        if query_geometry is not None and self.method != "ae":
            z = self.transfer(z, donor_geometry, query_geometry)
        return self.decode(z)

    def encode(self, x):
        return x[..., :8] if self.method == "raw" else self.encoder(x)

    def decode(self, z):
        return z if self.method == "raw" else self.decoder(z)


def traj_loss(pred, tgt):
    xyz = F.mse_loss(pred[..., :3], tgt[..., :3])
    q = F.normalize(pred[..., 3:7], dim=-1)
    rotation = (1 - (q * tgt[..., 3:7]).sum(-1).abs()).mean()
    grip = F.binary_cross_entropy_with_logits(pred[..., 7], (tgt[..., 7] > 0).float())
    return xyz + rotation + 0.5 * grip
