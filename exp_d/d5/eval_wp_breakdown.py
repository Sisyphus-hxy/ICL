#!/usr/bin/env python3
"""D5 Combination 120-Episode Stratified Physical Diagnosis & Refined 6-Way `wp` Breakdown.

Reuses D4.3.1's exact 120-episode stratified MuJoCo physical rollout client (`10 tasks x 12 layouts`:
6 `default` + 6 `shifted`, `seed_base=2000`, `EXEC_HORIZON=8`, `MAX_STEPS=550`) and exact 6-way
mutually-exclusive `refine_wp_subcat` classifier (`exp_d/d4_3_1/analyze_p0_placement.py`), without
modifying any files in `exp_d/d4_3_1/`.

Supports:
  - All 4 D5 16x16 Query models (`d5_base`, `d5_e38b`, `d5_cell_reuse`, `d5_relation`)
  - Historical 4x4 Query baseline `d2_e38b` (if needed for complete paired physical comparison)

Reports:
  - 6-way mutually-exclusive `wp` breakdown (`wrong_target`, `drop`, `near_goal_offset`,
    `release_or_collision_fail`, `timeout`, `undetermined`)
  - Release horizontal error (`d_goal_at_release_xy_m`), minimum horizontal approach distance
    (`min_d_goal_xy_m`), collision/knock/tip/bounce counts, and high-release (`z_excess > 9.5 cm`) counts.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d3.model import load_frozen_d3_encoder

import exp_d.d4_3_1 as d431_pkg
import exp_d.d4_3_1.diag_p0_placement_rollout as d431_roll
from exp_d.d4_3_1.analyze_p0_placement import SUBCATS, refine_wp_subcat, wilson_ci

from exp_d.d5 import (
    D5_DIAG_DIR,
    DEFAULT_SEED,
    HISTORICAL_4X4_REGISTRY,
    NUM_PATCHES_16X16,
    NUM_SPATIAL_TOKENS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
)
from exp_d.d5.policy import OnlineDINOv2P16x16Encoder, load_d5_policy_from_ckpt

_ORIG_DIAG_ENGINE = d431_roll.DiagnosticPolicyEngine


class D5DiagnosticPolicyEngine(_ORIG_DIAG_ENGINE):
    """Diagnostic engine supporting D5 16x16 Query models + fallback to original 4x4 models."""

    def __init__(self, *args: Any, **kwargs: Any):
        model_key = kwargs.get("model_key", args[0] if args else "")
        spec = d431_roll.MODEL_REGISTRY[model_key]
        if not spec.get("is_d5_16x16", False):
            super().__init__(*args, **kwargs)
            self._is_d5 = False
            return

        self._is_d5 = True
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
        fam = spec["encoder_family"]
        if fam == "d2":
            self.behavior_encoder = load_frozen_d2_encoder(spec["encoder_ckpt"], device=device)
        elif fam == "d3":
            self.behavior_encoder, _ = load_frozen_d3_encoder(spec["encoder_ckpt"], device=device)
        else:
            self.behavior_encoder = None
        self.policy, self.payload = load_d5_policy_from_ckpt(spec["combo_policy_ckpt"], device=device)

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.prompt_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_d5_prompts()

        if self.behavior_encoder is not None:
            del self.behavior_encoder
            self.behavior_encoder = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

        self._attn_records: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        self._lock = threading.Lock()
        lens = [int(v.shape[0]) for v in self.prompt_pre.values()]
        print(
            f"[D5DiagServer:{model_key}/{prompt_mode}] Ready prompts={len(self.prompt_pre)} "
            f"(steps={min(lens)}..{max(lens)}, demo_mode={self.policy.demo_mode}) "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_d5_prompts(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
        shift_off = COMBO_SHIFT_OFFSET if self.prompt_mode == "shifted" else 0
        jobs: List[Tuple[int, int, int, Dict[str, Any]]] = []
        for ti, task in enumerate(self.tasks):
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off
                rec = idx.test_by_task_demo[(task, f"demo_{di}")]
                jobs.append((ti, slot, di, rec))

        cache_latents, cache_spans = None, None
        cc_path = self.spec.get("chunk_cache")
        if cc_path is not None and Path(cc_path).is_file():
            c_pl = torch.load(Path(cc_path), map_location="cpu", weights_only=False)
            cache_latents = c_pl["chunk_latents"]
            cache_spans = c_pl["ep_chunk_spans"]

        jobs.sort(key=lambda x: (x[3]["patches_file"], int(x[3]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        for ti, slot, di, rec in jobs:
            gid = int(rec["ep_id"])
            if self.policy.demo_mode == "raw_s4":
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_768 = (
                    torch.from_numpy(arr)
                    .to(self.device)
                    .float()
                    .reshape(ln, NUM_SPATIAL_TOKENS, DINO_DIM)
                )
            elif (
                self.spec["encoder_family"] == "d3"
                and cache_latents is not None
                and cache_spans is not None
                and gid in cache_spans
            ):
                c_off, c_ln = cache_spans[gid]
                p_768 = cache_latents[c_off : c_off + c_ln].float().to(self.device)
            else:
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                assert self.behavior_encoder is not None
                p_768 = self.behavior_encoder.encode_s4_episode_to_chunks(
                    torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                )
            with amp_ctx:
                m_d = self.policy.project_demo_tokens(p_768.unsqueeze(0), demo_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
            self.prompt_meta[(ti, slot)] = {
                "task": self.tasks[ti],
                "demo_idx": int(di),
                "M": int(m_d.shape[1]),
            }
        mm_cache.clear()

    @torch.inference_mode()
    def predict_batch(
        self,
        items: List[Tuple[int, int, int, int, int, int, np.ndarray]],
    ) -> List[Tuple[np.ndarray, float, float]]:
        if not self._is_d5:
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
            h_q_raw, h_q_reader = self.policy.encode_query(obs_16x16)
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
            raw_slot = attn_stack[-1].float().mean(dim=1)  # (B, T_max*K)
            step_w = raw_slot.reshape(B, T_max, K).sum(dim=-1)
            weights = step_w / step_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            global_cond = self.policy.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw)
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
            attn_mean_all = attn_stack.float().mean(dim=2).reshape(4, B, T_max, K).cpu().numpy()
            attn_last_qcam = (
                attn_stack[-1]
                .float()
                .reshape(B, 2, 2, NUM_PATCHES_16X16, T_max, K)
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


def _register_d5_models(seed: int = DEFAULT_SEED) -> Path:
    out_root = D5_DIAG_DIR / "wp_breakdown"
    out_root.mkdir(parents=True, exist_ok=True)
    for v, spec in VARIANT_SPECS.items():
        entry = {
            "label": spec["label"],
            "is_d5_16x16": True,
            "family": "d5",
            "encoder_family": spec["encoder_family"],
            "encoder_ckpt": spec["encoder_ckpt"],
            "combo_policy_ckpt": variant_policy_dir(v, "combination", seed) / "best.pt",
            "chunk_cache": spec["chunk_cache"],
            "eval_combo_dir": variant_eval_dir(v, "combination", seed),
        }
        d431_pkg.MODEL_REGISTRY[v] = entry
        d431_roll.MODEL_REGISTRY[v] = entry

    # Also register historical D2 E38-B (4x4 Query) so all 3 historical baselines have 120-ep physics
    for hk in ("d2_e38b",):
        hspec = HISTORICAL_4X4_REGISTRY[hk]
        entry = {
            "label": hspec["label"],
            "is_d5_16x16": False,
            "family": hspec["family"],
            "encoder_ckpt": hspec["encoder_ckpt"],
            "combo_policy_ckpt": hspec["policy_dir"]["combination"] / "best.pt",
            "chunk_cache": hspec["chunk_cache"],
            "eval_combo_dir": hspec["eval_dir"]["combination"],
        }
        d431_pkg.MODEL_REGISTRY[hk] = entry
        d431_roll.MODEL_REGISTRY[hk] = entry

    d431_pkg.D431_P0_PLACE_DIR = out_root
    d431_roll.D431_P0_PLACE_DIR = out_root
    d431_roll.DiagnosticPolicyEngine = D5DiagnosticPolicyEngine
    d431_roll.__file__ = str(Path(__file__).resolve())
    return out_root


def _dist_stats(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not sub:
        return {"n": 0}
    mxy = np.array([float(r["min_d_goal_xy_m"]) for r in sub])
    rxy = np.array([float(r["d_goal_at_release_xy_m"]) for r in sub])
    zex = np.array([float(r["z_excess_at_rel_m"]) for r in sub])
    gdisp = np.array([float(r["max_goal_disp_m"]) for r in sub])
    # Filter valid release steps (`t_release >= 0`) for release-specific metrics
    rel_sub = [r for r in sub if int(r.get("t_release", -1)) >= 0]
    rxy_v = np.array([float(r["d_goal_at_release_xy_m"]) for r in rel_sub]) if rel_sub else rxy
    zex_v = np.array([float(r["z_excess_at_rel_m"]) for r in rel_sub]) if rel_sub else zex
    return {
        "n": len(sub),
        "n_released": len(rel_sub),
        "min_xy_cm_mean": round(float(mxy.mean() * 100.0), 2),
        "min_xy_cm_med": round(float(np.median(mxy) * 100.0), 2),
        "rel_xy_cm_mean": round(float(rxy_v.mean() * 100.0), 2),
        "rel_xy_cm_med": round(float(np.median(rxy_v) * 100.0), 2),
        "z_excess_cm_mean": round(float(zex_v.mean() * 100.0), 2),
        "max_goal_disp_cm_mean": round(float(gdisp.mean() * 100.0), 2),
    }


def summarize_refined_wp(model_key: str, out_root: Path) -> Dict[str, Any]:
    rows_path = out_root / model_key / "episodes_all.json"
    rows = json.loads(rows_path.read_text())
    N = len(rows)
    succ_rows = [r for r in rows if r["success"]]
    wp_rows_raw = [r for r in rows if (not r["success"]) and r["failure_type"] == "grasped_wrong_place_or_drop"]
    n_succ = len(succ_rows)
    n_wp = len(wp_rows_raw)
    n_wb = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "wrong_bowl_grasped")
    n_ng = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "never_grasped_approach_fail")
    n_grasped = N - n_ng

    sub_c = Counter()
    reason_c = Counter()
    wp_rows = []
    bib_s, bib_g, nbib_s, nbib_g = 0, 0, 0, 0
    for r in rows:
        is_bib = "bowl" in str(r["goal_entity"]).lower()
        grasped = r["failure_type"] != "never_grasped_approach_fail"
        if is_bib:
            bib_g += int(grasped)
            bib_s += int(r["success"])
        else:
            nbib_g += int(grasped)
            nbib_s += int(r["success"])
        if (not r["success"]) and r["failure_type"] == "grasped_wrong_place_or_drop":
            sc, fr = refine_wp_subcat(r)
            sub_c[sc] += 1
            reason_c[fr] += 1
            wp_rows.append((r, sc, fr))

    loc_exec = sub_c["near_goal_offset"] + sub_c["release_or_collision_fail"]
    wp_bd = {
        sc: {
            "count": int(sub_c[sc]),
            "pct_of_wp": round(100.0 * sub_c[sc] / max(n_wp, 1), 2),
            "pct_of_all": round(100.0 * sub_c[sc] / max(N, 1), 2),
        }
        for sc in SUBCATS
    }
    collision_reasons = {
        "knocked_goal_container": int(reason_c["knocked_goal_container"]),
        "bowl_tipped_on_rim": int(reason_c["bowl_tipped_on_rim"]),
        "bounced_or_rolled_off_rim": int(reason_c["bounced_or_rolled_off_rim"]),
        "released_too_high": int(reason_c["released_too_high"]),
        "center_release_rim_perch_or_snag": int(reason_c["center_release_rim_perch_or_snag"]),
    }
    res = {
        "model": model_key,
        "n_episodes": N,
        "sr_pct": round(100.0 * n_succ / max(N, 1), 2),
        "cond_sr_pct": round(100.0 * n_succ / max(n_grasped, 1), 2),
        "cond_sr_ci95": list(wilson_ci(n_succ, n_grasped)),
        "counts": {"succ": n_succ, "wp": n_wp, "wb": n_wb, "ng": n_ng, "grasped": n_grasped},
        "bowl_in_bowl_cond_sr_pct": round(100.0 * bib_s / max(bib_g, 1), 2),
        "bowl_in_bowl_counts": {"succ": bib_s, "grasped": bib_g},
        "non_bowl_in_bowl_cond_sr_pct": round(100.0 * nbib_s / max(nbib_g, 1), 2),
        "non_bowl_in_bowl_counts": {"succ": nbib_s, "grasped": nbib_g},
        "wp_breakdown_refined": wp_bd,
        "local_exec_count": int(loc_exec),
        "local_exec_pct_of_wp": round(100.0 * loc_exec / max(n_wp, 1), 2),
        "local_exec_ci95": list(wilson_ci(loc_exec, n_wp)),
        "collision_and_high_release": collision_reasons,
        "wp_fine_reasons": dict(reason_c.most_common()),
        "wp_minxy_le_10cm_pct": round(
            100.0 * sum(1 for r, _, _ in wp_rows if float(r["min_d_goal_xy_m"]) <= 0.10) / max(n_wp, 1),
            2,
        ),
        "physics_all_grasped": _dist_stats(succ_rows + wp_rows_raw),
        "physics_success": _dist_stats(succ_rows),
        "physics_wp": _dist_stats(wp_rows_raw),
    }
    atomic_write_json(res, out_root / model_key / "wp_refined_summary.json")
    return res


def main() -> None:
    ensure_dirs()
    out_root = _register_d5_models(DEFAULT_SEED)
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
                f"[D5 RefinedWP:{m_key}] N={res['n_episodes']} SR={res['sr_pct']}% condSR={res['cond_sr_pct']}% | "
                f"wp={res['counts']['wp']}: wrong_tgt={wb['wrong_target_approach']['count']} "
                f"drop={wb['drop_in_transit']['count']} offset={wb['near_goal_offset']['count']} "
                f"rel_col={wb['release_or_collision_fail']['count']} (high_rel={cr['released_too_high']}, "
                f"knock={cr['knocked_goal_container']}) | succ_relXY={ph_s.get('rel_xy_cm_mean')}cm "
                f"wp_relXY={ph_wp.get('rel_xy_cm_mean')}cm",
                flush=True,
            )


if __name__ == "__main__":
    main()
