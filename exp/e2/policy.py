"""Inference with RGB demo features, initial object geometry and current EEF proprioception."""

import numpy as np
import torch
from .common import OUT, sha
from .data import geometry, difference, world_pose
from .model import Autoencoder, Transfer


class RGBPolicy:
    """The same two checkpoints serve both simulators."""

    def __init__(
        self,
        ae_path=OUT / "phase1/model.pt",
        transfer_path=OUT / "phase2/transfer.pt",
        device="cuda",
    ):
        self.device = torch.device(device)
        ck = torch.load(ae_path, weights_only=True, map_location=self.device)
        transfer_ck = torch.load(
            transfer_path, weights_only=True, map_location=self.device
        )
        if transfer_ck["ae_sha"] != sha(ae_path):
            raise ValueError(
                "Transfer checkpoint was fitted with a different RGB autoencoder"
            )
        self.ae = Autoencoder().to(self.device).eval().requires_grad_(False)
        self.transfer = Transfer().to(self.device).eval().requires_grad_(False)
        self.ae.load_state_dict(ck["model"])
        self.transfer.load_state_dict(transfer_ck["model"])
        self.mean, self.std = ck["mean"], ck["std"]

    @torch.inference_mode()
    def embed(self, features):
        """Encode one complete donor clip from its cached [time, height, width, channels] features."""
        x = torch.as_tensor(features, device=self.device)
        if x.shape != (32, 8, 8, 768):
            raise ValueError(f"Unexpected JEPA feature dimensions {tuple(x.shape)}")
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            return self.ae.encoder(
                x[None].float() if self.device.type == "cpu" else x[None]
            ).float()

    @torch.inference_mode()
    def decode(self, latent, geometry_delta=None):
        """Return 192 local EEF waypoints with xyzw rotation and gripper logits."""
        if geometry_delta is not None:
            g = torch.as_tensor(
                geometry_delta, device=self.device, dtype=torch.float32
            ).reshape(1, 96)
            latent = self.transfer(latent, g)
        return (self.ae.decoder(latent) * self.std + self.mean)[0, :, :8].cpu().numpy()

    def plan(self, features, donor_geometry, query_geometry, current_eef):
        """Both geometries are (body names, initial world poses). Output is in the query world frame."""
        dg = difference(geometry(*donor_geometry), geometry(*query_geometry))
        local = self.decode(self.embed(features), dg)
        return world_pose(local, np.asarray(current_eef)), np.where(
            local[:, 7] > 0, 1.0, -1.0
        )
