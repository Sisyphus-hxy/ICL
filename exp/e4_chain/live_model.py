"""E4 Joint policy with causal query observations and a native 16-tick action window."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

from .model import BLOCK, JointChain, osc

HISTORY, CHUNK, EXECUTE = 2, 16, 12


def proprioception(xyz, rot, fingers):
    """BPP's XYZ, first two rotation-matrix rows and measured finger positions."""
    return np.concatenate([xyz, rot.as_matrix()[..., :2, :].reshape(*xyz.shape[:-1], 6), fingers], axis=-1).astype('float32')


def action10(raw):
    return proprioception(raw[..., :3], Rotation.from_rotvec(raw[..., 3:6]), raw[..., 6:])


def environment_actions(chunk):
    """Convert a BPP-format action chunk back into the simulator's 7D delta OSC."""
    rows = chunk[:, 3:9].reshape(-1, 2, 3)
    first = rows[:, 0] / np.linalg.norm(rows[:, 0], axis=1, keepdims=True).clip(1e-12)
    second = rows[:, 1] - (first * rows[:, 1]).sum(1, keepdims=True) * first
    second = second / np.linalg.norm(second, axis=1, keepdims=True).clip(1e-12)
    matrix = np.stack((first, second, np.cross(first, second)), axis=1)
    return np.c_[chunk[:, :3], Rotation.from_matrix(matrix).as_rotvec(), chunk[:, 9]]


def action10_tensor(raw):
    # Rodrigues' formula with the finite limits at zero, in FP32 even under AMP.
    with torch.autocast(raw.device.type, enabled=False):
        raw = raw.float()
        v = raw[..., 3:6]
        x, y, z = v.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*v.shape[:-1], 3, 3)
        theta = torch.linalg.vector_norm(v, dim=-1)[..., None, None]
        matrix = (torch.eye(3, device=v.device) + torch.sinc(theta / torch.pi) * skew
                  + .5 * torch.sinc(theta / (2 * torch.pi)).square() * (skew @ skew))
        return torch.cat([raw[..., :3], matrix[..., :2, :].flatten(-2), raw[..., 6:]], dim=-1)


class QueryObservations(nn.Module):
    def __init__(self, history=HISTORY, cameras=2):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 8, stride=8), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.spatial = nn.Parameter(torch.randn(1, 1, 16, 96) * .02)
        self.camera = nn.Parameter(torch.randn(1, cameras, 1, 96) * .02)
        self.time = nn.Parameter(torch.randn(history, 1, 1, 96) * .02)
        self.robot = nn.Linear(11, 96)

    def forward(self, rgb, state):
        # Training supplies upright uint8. The BPP query interface supplies floats in [0, 1].
        b = len(rgb)
        frames = rgb.flatten(0, 2).permute(0, 3, 1, 2).float()
        if rgb.dtype == torch.uint8:
            frames = frames.div(255)
        frames = F.interpolate(frames, (224, 224), mode='bilinear', align_corners=False)
        tokens = self.vision(frames).flatten(2).transpose(1, 2).reshape(b, self.time.size(0), self.camera.size(1), 16, 96)
        tokens = tokens + self.spatial + self.camera + self.time
        robot = self.robot(state) + self.time[:, 0, 0]
        return torch.cat([tokens.flatten(1, 3), robot], dim=1)


class LiveChain(JointChain):
    def __init__(self, slots, mean, std, proprio_mean, proprio_std):
        super().__init__(slots)
        self.behavior_encoder.requires_grad_(False)
        self.transfer.observations = QueryObservations()
        # The online interface has no simulator object poses.
        self.transfer.geometry.requires_grad_(False)
        self.transfer.body.requires_grad_(False)
        self.decoder.chunk_queries = nn.Parameter(self.decoder.time[:CHUNK // BLOCK].detach().clone())
        self.decoder.observation_project = nn.Linear(96, 192)
        self.register_buffer('plan_mean', mean.clone())
        self.register_buffer('plan_std', std.clone())
        self.register_buffer('proprio_mean', proprio_mean.clone())
        self.register_buffer('proprio_std', proprio_std.clone())

    def load_demo_encoder(self, state):
        prefix = 'behavior_encoder.'
        weights = {name.removeprefix(prefix): value for name, value in state.items() if name.startswith(prefix)}
        self.behavior_encoder.load_state_dict(weights, strict=True)

    def decode_chunk(self, z, obs):
        # Two readout tokens attend all 24 donor tokens. The existing shared
        # E4 decoder and eight-tick output head produce the native controls.
        decoder = self.decoder
        context = decoder.project(z) + decoder.time
        queries = decoder.chunk_queries.expand(len(z), -1, -1)
        hidden = decoder.temporal(torch.cat([context, decoder.observation_project(obs), queries], 1))[:, -len(decoder.chunk_queries):]
        plan = decoder.head(hidden).reshape(len(z), CHUNK, -1).float()
        return action10_tensor(osc(plan * self.plan_std + self.plan_mean))

    def observe(self, rgb, proprio):
        return self.transfer.observations(rgb, (proprio - self.proprio_mean) / self.proprio_std)

    def conditioned_action(self, z, obs, self_pairs=None):
        transfer = self.transfer
        context = torch.cat([transfer.project(z) + transfer.time, obs], 1)
        delta = transfer.delta(transfer.temporal(context)[:, :z.shape[1]]).float()
        # Identity examples teach the residual using its explicit zero target.
        # Their action labels still train the observation-conditioned decoder.
        correction = delta if self_pairs is None else torch.where(self_pairs[:, None, None], delta.detach(), delta)
        return self.decode_chunk(z + correction, obs), delta

    def predict_action(self, z, rgb, proprio):
        return self.conditioned_action(z, self.observe(rgb, proprio))

    def forward(self, z, rgb, proprio, self_pairs=None):
        action, delta = self.conditioned_action(z, self.observe(rgb, proprio), self_pairs)
        return action, self.decoder(z), z, delta


class PromptedLivePolicy:
    """Cache the E4 demo prompt and accept BPP's LIBERO query observation dictionary."""

    def __init__(self, model):
        self.model = model.eval()
        self.reset()

    def reset(self):
        self.z = None

    @torch.inference_mode()
    def prompt(self, demo_features):
        self.z = self.model.encode_demo(demo_features.to(self.model.plan_mean))

    @torch.inference_mode()
    def predict_action(self, obs_dict):
        if self.z is None:
            raise ValueError("Set the E4 video prompt before predicting actions")
        cameras = torch.stack((obs_dict['agentview_rgb'], obs_dict['eye_in_hand_rgb']), dim=2)
        if cameras.shape[:4] != (len(self.z), HISTORY, 2, 3):
            raise ValueError(f"Expected two observations per camera, got {tuple(cameras.shape)}")
        rgb = cameras.permute(0, 1, 2, 4, 5, 3).to(self.z.device)
        state = torch.cat([obs_dict[key] for key in ('ee_pos', 'ee_ori', 'gripper_states')], dim=-1)
        if state.shape != (len(self.z), HISTORY, 11):
            raise ValueError(f"Unexpected query proprioception {tuple(state.shape)}")
        actions, _ = self.model.predict_action(self.z, rgb, state.to(self.model.proprio_mean))
        return {'action': actions}
