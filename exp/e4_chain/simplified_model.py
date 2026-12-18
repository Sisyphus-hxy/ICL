"""E4-Simplified: decode a video latent, optionally corrected for a new layout."""

import torch
from torch import nn
from torch.nn import functional as F

from .live_model import CHUNK, HISTORY, QueryObservations
from .model import BLOCK, BehaviorEncoder, Decoder, LATENT, TOKENS, transformer

CHUNK_EXPERIMENT = "e4_simplified_native16_v1"
CLIP_EXPERIMENT = "e4_simplified_native16_clip_v1"
BPP_CLIP_EXPERIMENT = "e4_simplified_native16_clip_bpp_v1"
FIXED_BPP_EXPERIMENT = "e4_simplified_native16_clip_bpp_fixed_v1"
UNIQUE_BPP_EXPERIMENT = "e4_simplified_native16_clip_bpp_unique_v1"
BPP_EXPERIMENTS = (BPP_CLIP_EXPERIMENT, FIXED_BPP_EXPERIMENT, UNIQUE_BPP_EXPERIMENT)
CLIP_EXPERIMENTS = (CLIP_EXPERIMENT, *BPP_EXPERIMENTS)
CHUNK_RUNS = {CHUNK_EXPERIMENT: "simplified_chunk16", CLIP_EXPERIMENT: "simplified_chunk16_clip",
              BPP_CLIP_EXPERIMENT: "simplified_chunk16_clip_bpp",
              FIXED_BPP_EXPERIMENT: "simplified_chunk16_clip_bpp_fixed",
              UNIQUE_BPP_EXPERIMENT: "simplified_chunk16_clip_bpp_unique"}
CLIP_BACKBONE = "vit_base_patch16_clip_224.openai"


class CLIPPatchGrid(nn.Module):
    """Encode a full agent-view frame into the existing 4x4 observation token grid."""
    def __init__(self, weights=None):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            CLIP_BACKBONE, num_classes=0, pretrained=weights is not None,
            pretrained_cfg_overlay={"file": str(weights)} if weights is not None else None,
        )
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.projection = nn.Conv2d(self.backbone.num_features, 96, kernel_size=1)

    def forward(self, frames):
        # QueryObservations supplies upright, full-frame 224px RGB in [0,1].
        hidden = self.backbone.forward_features((frames - self.mean) / self.std)
        patches = hidden[:, self.backbone.num_prefix_tokens:]
        grid = patches.transpose(1, 2).reshape(len(frames), self.backbone.num_features,
                                               *self.backbone.patch_embed.grid_size)
        return self.projection(F.adaptive_avg_pool2d(grid, (4, 4)))


class RGBAction(nn.Module):
    def __init__(self):
        super().__init__()
        self.behavior_encoder = BehaviorEncoder()
        self.decoder = Decoder(output_dim=7)

    def encode_demo(self, features):
        z = self.behavior_encoder(features).float()
        return z * z.square().mean((1, 2), keepdim=True).clamp_min(1e-12).rsqrt()

    def forward(self, features):
        return self.decoder(self.encode_demo(features))


class ObservationTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(LATENT, 96)
        self.time = nn.Parameter(torch.randn(TOKENS, 96) * .02)
        self.temporal = transformer(96, 2)
        self.delta = nn.Linear(96, LATENT)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, z, obs):
        context = torch.cat([self.project(z) + self.time, obs], 1)
        return self.delta(self.temporal(context)[:, :z.size(1)]).float()


class JointTransfer(RGBAction):
    def __init__(self, *, stage1_weights=None, history=1, cameras=1):
        super().__init__()
        if stage1_weights is not None:
            self.load_state_dict(stage1_weights, strict=True)
        self.transfer = ObservationTransfer()
        self.observation_encoder = QueryObservations(history=history, cameras=cameras)
        self.register_buffer("proprio_mean", torch.zeros(11))
        self.register_buffer("proprio_std", torch.ones(11))

    def decode_query(self, z):
        return self.decoder(z)

    def predict_from_latent(self, z, rgb, proprio):
        if rgb.ndim == 4 and proprio.ndim == 2:
            rgb, proprio = rgb[:, None, None], proprio[:, None]
        history = self.observation_encoder.time.size(0)
        cameras = self.observation_encoder.camera.size(1)
        if (rgb.ndim != 6 or rgb.shape[:3] != (len(z), history, cameras) or rgb.shape[-1] != 3
                or proprio.shape != (len(z), history, 11)):
            raise ValueError(f"Expected upright RGB [B,{history},{cameras},H,W,3] and proprio [B,{history},11]")
        state = (proprio - self.proprio_mean) / self.proprio_std
        obs = self.observation_encoder(rgb, state)
        delta = self.transfer(z, obs)
        return self.decode_query(z + delta), z, delta

    def predict(self, features, rgb, proprio):
        """Normalized OSC, donor latent and correction from upright query RGB and proprio."""
        return self.predict_from_latent(self.encode_demo(features), rgb, proprio)

    def forward(self, features, rgb, proprio):
        query, z, delta = self.predict(features, rgb, proprio)
        return self.decoder(z), query, z, delta


class ChunkTransfer(JointTransfer):
    """Read 16 native actions from the corrected latent using the pretrained decoder."""
    def __init__(self, *, stage1_weights=None, experiment=CHUNK_EXPERIMENT, vision_weights=None):
        bpp = experiment in BPP_EXPERIMENTS
        super().__init__(stage1_weights=stage1_weights, history=HISTORY if bpp else 1, cameras=2 if bpp else 1)
        self.decoder.chunk_queries = nn.Parameter(self.decoder.time[:CHUNK // BLOCK].detach().clone())
        if experiment not in CHUNK_RUNS:
            raise ValueError(f"Unknown chunk policy {experiment}")
        if experiment in CLIP_EXPERIMENTS:
            self.observation_encoder.vision = CLIPPatchGrid(vision_weights)

    def decode_query(self, z):
        decoder = self.decoder
        context = decoder.project(z) + decoder.time
        readout = decoder.chunk_queries.expand(len(z), -1, -1)
        hidden = decoder.temporal(torch.cat((context, readout), dim=1))[:, -readout.size(1):]
        return decoder.head(hidden).reshape(len(z), CHUNK, decoder.output_dim).float()


@torch.inference_mode()
def demo_features_from_rgb(encoder, upright_rgb):
    """Apply the existing frozen JEPA cache recipe to one upright uint8 agent-view video."""
    from behavior_transfer.dataset import resized_rgb
    from behavior_transfer.sampling import frame_indices
    from e2.cache import encode

    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Expected the frozen V-JEPA 2.1 evaluation encoder")
    device = next(encoder.parameters()).device
    frames = upright_rgb[frame_indices(len(upright_rgb))]
    with torch.cuda.device(device):
        patches = encode(encoder, resized_rgb(frames, 384))
    return torch.from_numpy(patches).unsqueeze(0).to(device=device, dtype=torch.float32)
