"""Use the released per-suite checkpoint and its differentiable cross-attention memory."""

import sys
import numpy as np
import torch
from e2.common import ROOT

sys.path.insert(0, str(ROOT.parent / "bpp/experiments/oracle_gt"))
from eval_common import (
    load_policy,
    load_prompt,
    _convert_actions,
    _receding_rgb_numpy_thwc_to_float_chw,
    RotationTransformer,
)


class BPP:
    def __init__(self, key):
        suite = {"spatial": "spatial_combination", "chain": "goal_chain"}[key]
        ckpt = ROOT.parent / f"bpp/checkpoints/liberogen_{suite}_behavior_prompting.ckpt"
        self.policy, cfg, self.metadata = load_policy(ckpt, "cuda", 2)
        self.metadata.update(
            checkpoint=str(ckpt), diffusion_steps=self.policy.num_inference_steps
        )
        self.shape = cfg.task.shape_meta
        self.enc = self.policy.obs_encoder
        assert self.enc.prompt_with_obs_decoder_enabled and not self.enc.ignore_prompt
        assert self.enc.prompt_pos_emb.shape[-1] == 768 and self.policy.action_dim == 10
        self.policy.requires_grad_(False)
        self.rot = RotationTransformer("axis_angle", "rotation_6d")

    @torch.no_grad()
    def native(self, path, index):
        self.policy.reset()
        self.policy.prompt(load_prompt(path, self.shape, "cuda", index))
        z, mask = self.enc.prompt_tokens_cache, self.enc.prompt_mask_cache
        return z[:, ~mask[0]].clone() if mask is not None else z.clone()

    def install(self, memory, mask=None):
        assert (
            memory.ndim == 3 and memory.shape[-1] == self.enc.prompt_pos_emb.shape[-1]
        )
        self.enc.prompt_tokens_cache = memory
        self.enc.prompt_mask_cache = mask
        self.enc.is_prompted = True

    def observations(self, samples):
        base, wrist, states = [np.stack(x) for x in zip(*samples)]

        def cam(x):
            b, t, h, w, c = x.shape
            return _receding_rgb_numpy_thwc_to_float_chw(
                x.reshape(-1, h, w, c)
            ).reshape(b, t, 3, 224, 224)

        obs = dict(
            agentview_rgb=cam(base),
            eye_in_hand_rgb=cam(wrist),
            ee_pos=states[:, :, :3],
            ee_ori=self.rot.forward(states[:, :, 3:6]),
            gripper_states=states[:, :, 6:],
        )
        return {
            k: torch.tensor(v, device="cuda", dtype=torch.float32)
            for k, v in obs.items()
        }

    def batch(self, samples):
        actions = np.stack([r[-1] for r in samples])
        return dict(
            obs=self.observations([r[:-1] for r in samples]),
            action=torch.tensor(_convert_actions(actions, self.rot), device="cuda"),
        )

    def loss(self, memory, batch):
        self.install(memory)
        return self.policy.compute_loss(batch)

    @torch.no_grad()
    def actions(self, memory, obs, mask=None):
        self.install(memory, mask)
        pred = self.policy.predict_action(obs)["action"].cpu().numpy()
        return np.concatenate(
            [pred[:, :, :3], self.rot.inverse(pred[:, :, 3:9]), pred[:, :, 9:]], axis=-1
        )
