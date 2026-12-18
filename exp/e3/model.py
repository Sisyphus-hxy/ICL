import torch
from torch import nn
from e2.common import OUT as E2, read, sha
from e2.model import BehaviorEncoder, Transfer
from .data import POLICIES


class MemoryAdapter(nn.Module):
    """Learn which of the 16 RGB tokens predict each native memory slot."""

    def __init__(self, key):
        super().__init__()
        cf = key == "cf"
        banks, slots, width = (4, 32, 2048) if cf else (1, 16, 768)
        position = torch.arange(slots) * 15 / (slots - 1)
        logits = -(position[:, None] - torch.arange(16)[None]).abs()
        self.mix = nn.Parameter(logits.repeat(banks, 1, 1))
        self.readouts = nn.ModuleList(nn.Linear(48, width) for _ in range(banks))
        self.register_buffer("mean", torch.zeros(slots * banks, width))
        self.register_buffer("scale", torch.ones(slots * banks, 1))

    def forward(self, z):
        parts = [
            proj(weights.softmax(-1) @ z)
            for weights, proj in zip(self.mix, self.readouts)
        ]
        return self.mean + self.scale * torch.cat(parts, dim=1)


class E3(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BehaviorEncoder()
        self.adapters = nn.ModuleDict({k: MemoryAdapter(k) for k in POLICIES})
        self.transfer = Transfer()

    def warm_start(self):
        path = E2 / "phase1/model.pt"
        assert sha(path) == read(E2 / "phase1/acceptance.json")["model_sha"]
        ck = torch.load(path, map_location="cpu", weights_only=True)["model"]
        self.encoder.load_state_dict(
            {k[8:]: v for k, v in ck.items() if k.startswith("encoder.")}
        )

    def memory(self, key, z, geometry=None):
        return self.adapters[key](z if geometry is None else self.transfer(z, geometry))
