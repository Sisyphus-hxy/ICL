#!/usr/bin/env python3
"""D5.1 Combination 120-Episode Stratified Physical Diagnosis & Refined 6-Way `wp` Breakdown.

Reuses D4.3.1's exact 120-episode stratified MuJoCo physical rollout client (`10 tasks x 12 layouts`:
6 `default` + 6 `shifted`, `seed_base=2000`) and exact 6-way `refine_wp_subcat` classifier,
without modifying any files in `exp_d/d4_3_1/` or `exp_d/d5/`.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import extract_exec_actions
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, EXEC_HORIZON
from e5.train import atomic_write_json
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import ACTION_DIM_10D, ACTION_HORIZON, DINO_DIM, DINOV2_P4X4_CACHE_DIR

import exp_d.d4_3_1 as d431_pkg
import exp_d.d4_3_1.diag_p0_placement_rollout as d431_roll
from exp_d.d4_3_1.analyze_p0_placement import SUBCATS, refine_wp_subcat, wilson_ci
from exp_d.d5.eval_wp_breakdown import _dist_stats, summarize_refined_wp

from exp_d.d5_1 import (
    ARM_SPECS,
    D3_CELL_REUSE_CHUNK_CACHE,
    D3_CELL_REUSE_ENCODER_CKPT,
    D51_DIAG_DIR,
    DEFAULT_SEED,
    NUM_PATCHES_16X16,
    arm_eval_dir,
    arm_policy_dir,
    ensure_dirs,
)
from exp_d.d5_1.policy import OnlineDINOv2P16x16Encoder, load_d51_policy_from_ckpt

_ORIG_DIAG_ENGINE = d431_roll.DiagnosticPolicyEngine


class D51DiagnosticPolicyEngine(_ORIG_DIAG_ENGINE):
    """Diagnostic engine supporting D5.1 Arms A, B, C."""

    def __init__(self, *args: Any, **kwargs: Any):
        model_key = kwargs.get("model_key", args[0] if args else "")
        spec = d431_roll.MODEL_REGISTRY[model_key]
        if not spec.get("is_d51", False):
            super().__init__(*args, **kwargs)
            self._is_d51 = False
            return

        self._is_d51 = True
        prompt_mode = kwargs["prompt_mode"]
        device = kwargs["device"]
        attn_out_path = kwargs.get("attn_out_path", None)
        use_bf16 = kwargs.get("use_bf16", True)

        self.model_key = model_key
        self.spec = spec
        self.prompt_mode = prompt_mode
        self.device = device
        self.attn_out_path = Path(attn_out_path) if attn_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.intervention_mode = "none"
        self.boost_beta = 0.0
        self.intervention_seed = 4310
        self.demo_oracle = None

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks()
        self.visual = OnlineDINOv2P16x16Encoder(device=device)
        self.policy, self.payload = load_d51_policy_from_ckpt(spec["combo_policy_ckpt"], device=device)

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.prompt_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_d51_prompts()

        self._attn_records: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        self._lock = threading.Lock()
        lens = [int(v.shape[0]) for v in self.prompt_pre.values()]
        print(
            f"[D5.1 DiagServer:{model_key}/{prompt_mode}] Ready prompts={len(self.prompt_pre)} "
            f"(steps={min(lens)}..{max(lens)}, arch={self.policy.arch_mode}) "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_d51_prompts(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
        shift_off = COMBO_SHIFT_OFFSET if self.prompt_mode == "shifted" else 0
        c_pl = torch.load(D3_CELL_REUSE_CHUNK_CACHE, map_location="cpu", weights_only=False)
        cache_latents = c_pl["chunk_latents"]
        cache_spans = c_pl["ep_chunk_spans"]

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        for ti, task in enumerate(self.tasks):
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off
                rec = idx.test_by_task_demo[(task, f"demo_{di}")]
                gid = int(rec["ep_id"])
                c_off, c_ln = cache_spans[gid]
                p_768 = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                with amp_ctx:
                    m_d = self.policy.project_demo_tokens(p_768.unsqueeze(0), demo_pad_mask=None)
                self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
                self.prompt_meta[(ti, slot)] = {
                    "task": task,
                    "demo_idx": int(di),
                    "M": int(m_d.shape[1]),
                }

    @torch.inference_mode()
    def predict_batch(
        self,
        items: List[Tuple[int, int, int, int, int, int, np.ndarray]],
    ) -> List[Tuple[np.ndarray, float, float]]:
        if not self._is_d51:
            return super().predict_batch(items)

        B = len(items)
        rgbs = np.stack([it[6] for it in items], axis=0)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        obs_flat = self.visual.encode_dual_camera_uint8(
            av, eh, convention="opengl", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )
        obs_16x16 = obs_flat.view(B, 2, 2, NUM_PATCHES_16X16, DINO_DIM).float()

        mems = [self.prompt_pre[(it[0], it[1])] for it in items]
        lens = [int(m.shape[0]) for m in mems]
        T_max = max(lens)
        K = self.policy.latent_slots
        D_r = self.policy.reader_dim
        pre_pad = torch.zeros((B, T_max, K, D_r), device=self.device, dtype=torch.float32)
        demo_pad_mask = torch.ones((B, T_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            pre_pad[i, :ml] = m
            demo_pad_mask[i, :ml] = False

        init_noise = torch.empty((B, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32)
        for i, it in enumerate(items):
            g = torch.Generator(device="cpu").manual_seed(int(it[2]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=g)
        init_noise = init_noise.to(self.device)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            h_q_skip_raw, h_q_reader = self.policy.encode_query(obs_16x16=obs_16x16)
            m_flat = pre_pad.reshape(B, T_max * K, D_r)
            pad_flat = demo_pad_mask[:, :, None].expand(B, T_max, K).reshape(B, T_max * K)
            z_ref, attn_stack = self.policy.reference_reader(
                m_flat,
                h_q_reader,
                demo_pad_mask=pad_flat,
                need_weights=True,
                average_attn_weights=True,
            )
            assert attn_stack is not None
            raw_slot = attn_stack[-1].float().mean(dim=1)
            step_w = raw_slot.reshape(B, T_max, K).sum(dim=-1)
            weights = step_w / step_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            global_cond = self.policy.build_global_cond(
                z_ref, h_q_skip_raw, obs_16x16=obs_16x16, no_demo=False, return_aux=False
            )
            sample = init_noise.to(device=self.device, dtype=torch.float32).clone()
            self.policy.noise_scheduler.set_timesteps(self.policy.num_inference_steps, device=self.device)
            for t in self.policy.noise_scheduler.timesteps:
                t_b = t.expand(B) if t.ndim == 0 else t
                eps = self.policy.action_decoder(
                    sample.to(dtype=global_cond.dtype), t_b, global_cond=global_cond
                ).float()
                sample = self.policy.noise_scheduler.step(eps, t, sample).prev_sample
            action_10d = self.policy.action_normalizer.unnormalize(sample)

        act_7d = extract_exec_actions(action_10d, exec_horizon=EXEC_HORIZON).cpu().numpy()
        w_np = weights.float().cpu().numpy()

        if self.attn_out_path is not None:
            q_per_cam = self.policy.reader_grid * self.policy.reader_grid
            attn_mean_all = attn_stack.float().mean(dim=2).reshape(4, B, T_max, K).cpu().numpy()
            attn_last_qcam = (
                attn_stack[-1]
                .float()
                .reshape(B, 2, 2, q_per_cam, T_max, K)
                .mean(dim=(1, 3))
                .cpu()
                .numpy()
            )
            with self._lock:
                for i, it in enumerate(items):
                    ti, slot, _ss, _ov, layout_id, replan_idx, _rgb = it
                    ml = lens[i]
                    a4 = attn_mean_all[:, i, :ml, :].astype(np.float16)
                    sink4 = (1.0 - a4.astype(np.float32).sum(axis=(1, 2))).clip(0.0, 1.0)
                    lq = attn_last_qcam[i, :, :ml, :].astype(np.float16)
                    self._attn_records[(int(ti), int(layout_id))].append(
                        {
                            "replan_idx": int(replan_idx),
                            "donor_slot": int(slot),
                            "demo_idx": int(self.prompt_meta[(ti, slot)]["demo_idx"]),
                            "attn_4_m_32": a4,
                            "sink_4": sink4,
                            "last_qcam_2_m_32": lq,
                        }
                    )

        results: List[Tuple[np.ndarray, float, float]] = []
        for i in range(B):
            ml = lens[i]
            wi = w_np[i, :ml]
            results.append(
                (np.ascontiguousarray(act_7d[i], dtype=np.float32), float(np.argmax(wi)), float(np.max(wi)))
            )
        return results


def _register_d51_models(seed: int = DEFAULT_SEED) -> Path:
    out_root = D51_DIAG_DIR / "wp_breakdown"
    out_root.mkdir(parents=True, exist_ok=True)
    for arm, spec in ARM_SPECS.items():
        entry = {
            "label": spec["label"],
            "is_d51": True,
            "family": "d5_1",
            "encoder_family": "d3",
            "encoder_ckpt": D3_CELL_REUSE_ENCODER_CKPT,
            "combo_policy_ckpt": arm_policy_dir(arm, "combination", seed) / "best.pt",
            "chunk_cache": D3_CELL_REUSE_CHUNK_CACHE,
            "eval_combo_dir": arm_eval_dir(arm, "combination", seed),
        }
        d431_pkg.MODEL_REGISTRY[arm] = entry
        d431_roll.MODEL_REGISTRY[arm] = entry

    d431_pkg.D431_P0_PLACE_DIR = out_root
    d431_roll.D431_P0_PLACE_DIR = out_root
    d431_roll.DiagnosticPolicyEngine = D51DiagnosticPolicyEngine
    d431_roll.__file__ = str(Path(__file__).resolve())
    return out_root


def main() -> None:
    ensure_dirs()
    out_root = _register_d51_models(DEFAULT_SEED)
    d431_roll.main()
    if "--role" in sys.argv:
        r_idx = sys.argv.index("--role")
        if r_idx + 1 < len(sys.argv) and sys.argv[r_idx + 1] == "eval" and "--model" in sys.argv:
            m_key = sys.argv[sys.argv.index("--model") + 1]
            res = summarize_refined_wp(m_key, out_root)
            wb = res["wp_breakdown_refined"]
            cr = res["collision_and_high_release"]
            ph_wp = res["physics_wp"]
            ph_s = res["physics_success"]
            print(
                f"[D5.1 RefinedWP:{m_key}] N={res['n_episodes']} SR={res['sr_pct']}% condSR={res['cond_sr_pct']}% | "
                f"wp={res['counts']['wp']}: wrong_tgt={wb['wrong_target_approach']['count']} "
                f"drop={wb['drop_in_transit']['count']} offset={wb['near_goal_offset']['count']} "
                f"rel_col={wb['release_or_collision_fail']['count']} (high_rel={cr['released_too_high']}, "
                f"knock={cr['knocked_goal_container']}) | succ_relXY={ph_s.get('rel_xy_cm_mean')}cm "
                f"wp_relXY={ph_wp.get('rel_xy_cm_mean')}cm",
                flush=True,
            )


if __name__ == "__main__":
    main()
