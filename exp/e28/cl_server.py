"""E28-CL Batched GPU Policy Server for Closed-Loop LIBERO Goal Chain Evaluation.

Serves the exact trained E28 Stage 1B `s1b_e28_b_e27_tokens` checkpoint (100% frozen
`E24-B0` base policy + 14.13M `IndependentMemoryModule`, ZERO retraining, ZERO
architecture modification) across all 6 E28-CL experimental conditions:
  - A (`A_intact_no_mem`)        : Intact Demo, No Memory (`mask_mode=none, mem_mode=none`)
  - B (`B_masked_no_mem`)        : Incomplete Demo (critical step masked), No Memory
  - C (`C_masked_e27_mem`)       : Incomplete Demo + Auto-Retrieved E27 Top-4 Memory
  - D (`D_masked_rand_mem`)      : Incomplete Demo + Random V100 Top-4 Memory
  - E (`E_masked_wrong_task_mem`): Incomplete Demo + Wrong-Task Top-4 Memory
  - F (`F_no_demo_mem_only`)     : No Demo (`no_demo=True`) + Memory-Only (E27 Top-4)

Strict Zero-Leakage & Offline-Consistency Guarantees:
  - Exact same `ExperienceConditionedPolicy.predict_action(...)` forward pass as offline Readout.
  - Masked Demo slots have exact ZERO value AFTER `normalize_z` (`v_demo[S_mask] == 0.0`)
    and `h_mem[S_mask] == 0.0` with `src_key_padding_mask=S_mask` inside `demo_context`,
    preserving exact temporal slot indices `0..M-1` with ZERO temporal misalignment!
  - In `e27_blind` mode, masked slots NEVER peek at masked Demo features: Memory for masked
    slots is filled strictly by V100 video temporal continuation (`j_r + dm`) from the nearest
    unmasked Demo slot's E27 Top-4 V100 matches!
"""

from __future__ import annotations

import argparse
import atexit
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from e5.actions import extract_exec_actions
from e5.policy_server import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.train import atomic_write_json
from e5.vision import BPPVisualEncoder
from e7.policy_server import SHIFT_OFFSET
from e20 import ACTION_DIM_10D, ACTION_HORIZON, BEHAVIOR_STRIDE, BPP_CKPT, EXEC_HORIZON
from e20.encoders import encode_demo_clips_from_features
from e20.policy_server import EVAL_DEMO_CLIP_CACHE
from e21 import EMBED_DIM, NUM_BEHAVIOR_TOKENS
from e21.policy import _sinusoidal_pos_encoding
from e21.policy_server import E21UnixServer, load_e21_policy_from_ckpt

from . import E24_B0_CKPT, E28_MODELS_DIR
from .cl_retrieval import TEST_DEMO_E27_BANK_PATH, V100_BANK_CACHE_PATH
from .policy import ExperienceConditionedPolicy


def select_critical_mask_slots(gp_prob: np.ndarray, mask_mode: str) -> np.ndarray:
    """Select boolean mask `(M,)` (`True` = masked in Demo) strictly from video-only
    frozen S5 Action Proxy gripper-phase probabilities `gp_prob (M, 5)`:
      0=open_hold, 1=grasp_transition, 2=close_hold, 3=release_transition, 4=other.
    """
    M = int(gp_prob.shape[0])
    mask = np.zeros(M, dtype=bool)
    if mask_mode == "none" or M <= 2:
        return mask

    gp_pred = gp_prob.argmax(axis=-1)
    # Grasp + Release likelihood score per slot
    gr_score = gp_prob[:, 1] + gp_prob[:, 3]

    if mask_mode == "step2_interact":
        # Mask one complete critical local interaction step (last Grasp -> its Release window),
        # preserving all temporal indices 0..M-1 and remaining intact trajectory!
        grasp_idx = np.flatnonzero(gp_pred == 1)
        rel_idx = np.flatnonzero(gp_pred == 3)
        if len(grasp_idx) > 0:
            mg = int(grasp_idx[-1])
            later_rel = rel_idx[rel_idx > mg]
            if len(later_rel) > 0:
                mr = int(later_rel[0])
                lo, hi = mg, min(mr, M - 1)
            else:
                # Expand through following close_hold/interaction slots (typically 3-5 slots)
                lo = mg
                hi = min(mg + 4, M - 1)
                while hi + 1 < M and gp_pred[hi + 1] in (2, 3) and (hi - lo + 1) < max(6, M // 2):
                    hi += 1
        elif len(rel_idx) > 0:
            mr = int(rel_idx[-1])
            lo = max(1, mr - 3)
            hi = mr
        else:
            # Fallback: peak Grasp/Release probability window of 4 slots
            center = int(np.argmax(gr_score))
            lo = max(1, center - 1)
            hi = min(M - 1, lo + 3)

        # Ensure slot 0 (initial context) remains unmasked so blind continuation always has a predecessor
        if lo == 0 and M > 2:
            lo = 1
        # Cap at 55% of Demo length so Demo remains "Incomplete" rather than "Empty"
        max_len = max(2, int(round(0.55 * M)))
        if (hi - lo + 1) > max_len:
            hi = lo + max_len - 1
        mask[lo : hi + 1] = True
        return mask

    if mask_mode == "grasp_release_win":
        # Mask Grasp and Release transitions (+/- 1 neighbor)
        grasp_idx = np.flatnonzero(gp_pred == 1)
        rel_idx = np.flatnonzero(gp_pred == 3)
        centers = list(grasp_idx.tolist()) + list(rel_idx.tolist())
        if not centers:
            centers = [int(np.argmax(gr_score))]
        for c in centers:
            for d in (-1, 0, 1):
                p = c + d
                if 1 <= p < M:
                    mask[p] = True
        # Ensure at least 35% of slots remain unmasked
        if mask.sum() > int(0.65 * M):
            keep_n = max(2, M - int(0.65 * M))
            # Keep lowest gr_score slots unmasked
            order = np.argsort(gr_score)
            mask[:] = True
            mask[0] = False
            mask[order[:keep_n]] = False
        return mask

    if mask_mode == "all_interact":
        # Mask all detected Grasp (1), Close-Hold (2), Release (3) slots (keep slot 0 unmasked)
        mask = np.isin(gp_pred, [1, 2, 3])
        mask[0] = False
        if not mask.any():
            center = max(1, int(np.argmax(gr_score)))
            mask[center : min(M, center + 3)] = True
        if (~mask).sum() < 2:
            order = np.argsort(gr_score)
            mask[order[:2]] = False
        return mask

    raise ValueError(f"Unknown mask_mode={mask_mode!r}")


@torch.inference_mode()
def precompute_masked_demo(
    base_policy: Any,
    h_mem: torch.Tensor,          # (M, 4, 768)
    b_mem: torch.Tensor,          # (M, 4, 768)
    mask_slots: np.ndarray,       # (M,) bool, True = masked out in Demo
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(k_demo (M*4, 768), v_demo (M*4, 768))` with exact zero behavior & visual
    leakage on `mask_slots` while preserving exact temporal slot indices `0..M-1`.

    When `not mask_slots.any()`, returns bit-exact `base_policy.precompute_demo(...)`!
    """
    M, K, D = b_mem.shape
    if not bool(np.any(mask_slots)):
        k_d, v_d = base_policy.precompute_demo(h_mem.unsqueeze(0), b_mem.unsqueeze(0))
        return k_d.squeeze(0).float().contiguous(), v_d.squeeze(0).float().contiguous()

    device = h_mem.device
    mask_t = torch.from_numpy(mask_slots.astype(np.bool_)).to(device)  # (M,)

    # 1. Zero masked slots BEFORE demo_context AND pass src_key_padding_mask so masked slots
    #    never contaminate unmasked slots while exact sinusoidal positions 0..M-1 are preserved!
    h_m = h_mem.unsqueeze(0).clone()  # (1, M, 4, 768)
    h_m[:, mask_t] = 0.0

    reader = base_policy.reader
    x = reader.k_in_proj(reader.k_in_norm(h_m.reshape(1, M, reader.in_dim)))
    pe = _sinusoidal_pos_encoding(M, reader.embed_dim, device).to(dtype=x.dtype)
    x = x + pe
    k_vis = reader.demo_context(x, src_key_padding_mask=mask_t.unsqueeze(0))  # (1, M, D)
    k_vis = k_vis.masked_fill(mask_t[None, :, None], 0.0)

    # 2. Normalize b_mem FIRST, then EXPLICITLY ZERO masked slots so v_demo[S_mask] == 0.0!
    b_norm = base_policy.normalize_z(b_mem.unsqueeze(0)).to(dtype=h_m.dtype)  # (1, M, K, D)
    b_norm = b_norm.masked_fill(mask_t[None, :, None, None], 0.0)

    b_key = reader.b_key_proj(reader.b_key_norm(b_norm))
    k_tok = reader.k_tok_norm(k_vis.unsqueeze(2) + reader.tok_key_emb + b_key)
    # Also zero k_tok on masked slots cleanly
    k_tok = k_tok.masked_fill(mask_t[None, :, None, None], 0.0)

    k_demo = k_tok.reshape(M * K, D).float().contiguous()
    v_demo = b_norm.reshape(M * K, D).float().contiguous()
    return k_demo, v_demo


def build_memory_indices_for_demo(
    *,
    demo_info: Dict[str, np.ndarray],
    mask_slots: np.ndarray,
    mem_mode: str,
    top_r: int,
    wrong_demo_info: Optional[Dict[str, np.ndarray]],
    train_global: np.ndarray,
    ep_end_of_seg: np.ndarray,
    rng_seed: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return `(exp_seg (M, R) int64, exp_sc (M, R) float32)` or `None` for `mem_mode='none'`."""
    if mem_mode == "none":
        return None
    M = int(demo_info["e27_seg"].shape[0])

    if mem_mode == "e27_direct":
        return demo_info["e27_seg"][:, :top_r].astype(np.int64), demo_info["e27_sc"][:, :top_r].astype(np.float32)

    if mem_mode == "e27_blind":
        # Strictly ZERO peeking at masked Demo slots!
        # Unmasked slots use frozen E27 Top-R; masked slots use V100 video temporal continuation
        # `min(j_prev + dm, ep_end_of_seg[j_prev])` from nearest preceding unmasked slot!
        base_seg = demo_info["e27_seg"][:, :top_r].astype(np.int64).copy()
        base_sc = demo_info["e27_sc"][:, :top_r].astype(np.float32).copy()
        unmasked = np.flatnonzero(~mask_slots)
        assert len(unmasked) > 0, "At least one Demo slot must remain unmasked for e27_blind"
        for m in np.flatnonzero(mask_slots):
            prev_cands = unmasked[unmasked < m]
            if len(prev_cands) > 0:
                mp = int(prev_cands[-1])
                dm = int(m - mp)
                for r in range(top_r):
                    jp = int(base_seg[mp, r])
                    base_seg[m, r] = min(jp + dm, int(ep_end_of_seg[jp]))
                base_sc[m] = base_sc[mp]
            else:
                mn = int(unmasked[0])
                base_seg[m] = base_seg[mn]
                base_sc[m] = base_sc[mn]
        return base_seg, base_sc

    if mem_mode == "random":
        rng = np.random.default_rng(rng_seed)
        r_pos = rng.integers(0, len(train_global), size=(M, top_r))
        r_seg = train_global[r_pos].astype(np.int64)
        r_sc = np.zeros((M, top_r), dtype=np.float32)
        return r_seg, r_sc

    if mem_mode == "wrong_task":
        assert wrong_demo_info is not None
        w_seg_src = wrong_demo_info["e27_seg"][:, :top_r].astype(np.int64)
        w_sc_src = wrong_demo_info["e27_sc"][:, :top_r].astype(np.float32)
        Mw = int(w_seg_src.shape[0])
        # Align length cleanly to M without modifying Demo length
        idx_map = np.minimum(np.arange(M, dtype=np.int64), Mw - 1)
        return w_seg_src[idx_map], w_sc_src[idx_map]

    raise ValueError(f"Unknown mem_mode={mem_mode!r}")


class E28CLBatchedEngine:
    """Offline-consistent batched GPU inference engine for E28-CL closed-loop evaluation."""

    def __init__(
        self,
        *,
        e28_run_key: str = "s1b_e28_b_e27_tokens",
        prompt_mode: str = "default",
        mask_mode: str = "none",
        mem_mode: str = "none",
        force_no_demo: bool = False,
        top_r: int = 4,
        device: torch.device = torch.device("cuda"),
        use_bf16: bool = True,
        telemetry_path: Optional[Path] = None,
    ):
        self.e28_run_key = str(e28_run_key)
        self.prompt_mode = str(prompt_mode)
        self.mask_mode = str(mask_mode)
        self.mem_mode = str(mem_mode)
        self.force_no_demo = bool(force_no_demo)
        self.top_r = int(top_r)
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.telemetry_path = telemetry_path
        self.tasks = get_chain_tasks()

        t0 = time.monotonic()
        self.visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()

        # 1. Load strictly frozen E24-B0 base policy + trained E28-B IndependentMemoryModule
        base_b0, self.encoder, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=device)
        base_b0.eval()
        ck_path = E28_MODELS_DIR / self.e28_run_key / "ema_final.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        spec = ck.get("spec", {})
        self.policy = ExperienceConditionedPolicy(
            base_policy=base_b0,
            exp_mode=str(ck.get("exp_mode", spec.get("exp_mode", "indep_tokens"))),
            use_compat_prior=bool(spec.get("use_compat_prior", True)),
            use_v0_key=bool(spec.get("use_v0_key", True)),
            use_temporal_up=bool(spec.get("use_temporal_up", True)),
        ).to(device)
        assert ck["token_module"] is not None
        self.policy.token_module.load_state_dict(ck["token_module"], strict=True)
        for p in self.policy.parameters():
            p.requires_grad_(False)
        self.policy.eval()

        # 2. Load precomputed test-Demo E27 retrieval bank & V100 feature bank
        e27_bank = torch.load(TEST_DEMO_E27_BANK_PATH, map_location="cpu", weights_only=False)
        assert e27_bank["uses_u95_actions"] is False and e27_bank["uses_query_future_frames"] is False
        self._e27_demos: Dict[str, Dict[str, np.ndarray]] = e27_bank["demos"]

        v100_pl = torch.load(V100_BANK_CACHE_PATH, map_location="cpu", weights_only=False)
        assert v100_pl["uses_u95_actions"] is False and v100_pl["uses_val_or_test_segments"] is False
        self._train_global = v100_pl["train_global_seg_idx"].astype(np.int64)
        self._ep_end_of_seg = v100_pl["ep_end_of_seg"].astype(np.int64)
        # Keep full mem_b and seg_v0 on GPU (~2.1 GB fp16) for O(1) Demo memory pre-encoding
        self._v100_b_fp16 = v100_pl["mem_b_fp16"]    # CPU fp16 (gather once per Demo at startup!)
        self._v100_v0_fp16 = v100_pl["seg_v0_fp16"]  # CPU fp16

        # 3. Pre-encode all prompts for this prompt_mode
        self.prompt_memories: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._mask_audit_records: List[Dict[str, Any]] = []
        self._preencode_all_prompts()

        # Free CPU bank after pre-encoding all prompts
        del self._v100_b_fp16, self._v100_v0_fp16

        # Server-side telemetry accumulators
        self._n_calls = 0
        self._sum_mem_w = 0.0
        self._sum_gate = 0.0
        self._sum_rel_cond = 0.0
        self._sum_eff_exp = 0.0

        fracs = [r["masked_frac"] for r in self._mask_audit_records]
        print(
            f"[E28-CL Server] Ready: ckpt={self.e28_run_key} prompt={self.prompt_mode} "
            f"mask={self.mask_mode} mem={self.mem_mode} no_demo={self.force_no_demo} top_r={self.top_r} "
            f"prompts={len(self.prompt_memories)} mean_masked_frac={100*np.mean(fracs):.1f}% "
            f"device={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    def save_telemetry(self) -> None:
        if self.telemetry_path is None:
            return
        n = max(self._n_calls, 1)
        payload = {
            "e28_run_key": self.e28_run_key,
            "prompt_mode": self.prompt_mode,
            "mask_mode": self.mask_mode,
            "mem_mode": self.mem_mode,
            "force_no_demo": self.force_no_demo,
            "top_r": self.top_r,
            "total_inference_items": int(self._n_calls),
            "mean_mem_attn_weight_pct": round(100.0 * self._sum_mem_w / n, 2),
            "mean_gate_val": round(self._sum_gate / n, 4),
            "mean_rel_cond_delta_pct": round(100.0 * self._sum_rel_cond / n, 2),
            "mean_eff_num_exp": round(self._sum_eff_exp / n, 2),
            "num_prompts": len(self._mask_audit_records),
            "mean_masked_slots": round(float(np.mean([r["n_masked"] for r in self._mask_audit_records])), 2),
            "mean_total_slots": round(float(np.mean([r["M"] for r in self._mask_audit_records])), 2),
            "mean_masked_frac_pct": round(100.0 * float(np.mean([r["masked_frac"] for r in self._mask_audit_records])), 2),
            "sample_masks": self._mask_audit_records[:12],
        }
        atomic_write_json(payload, self.telemetry_path)

    @torch.inference_mode()
    def _encode_one_prompt(
        self,
        *,
        demo_key: str,
        wrong_demo_key: str,
        demo_feats: torch.Tensor,
        rng_seed: int,
    ) -> Dict[str, Any]:
        feats_gpu = demo_feats.to(self.device, dtype=torch.float32)
        h_mem, b_mem, _ = encode_demo_clips_from_features(
            self.encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=self.use_bf16
        )
        demo_info = self._e27_demos[demo_key]
        wrong_info = self._e27_demos[wrong_demo_key]
        M = int(h_mem.shape[0])
        assert demo_info["e27_seg"].shape[0] == M

        mask_slots = select_critical_mask_slots(demo_info["gp_prob"], self.mask_mode)
        self._mask_audit_records.append(
            {
                "demo_key": demo_key,
                "M": M,
                "n_masked": int(mask_slots.sum()),
                "masked_frac": float(mask_slots.mean()),
                "masked_indices": np.flatnonzero(mask_slots).tolist(),
            }
        )

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            k_d, v_d = precompute_masked_demo(self.policy.base, h_mem, b_mem, mask_slots)

        # Also zero raw h_mem / b_mem on masked slots for complete belt-and-suspenders hygiene
        h_mem_store = h_mem.clone()
        b_mem_store = b_mem.clone()
        if np.any(mask_slots):
            mt = torch.from_numpy(mask_slots).to(self.device)
            h_mem_store[mt] = 0.0
            b_mem_store[mt] = 0.0

        mem_pair = build_memory_indices_for_demo(
            demo_info=demo_info,
            mask_slots=mask_slots,
            mem_mode=self.mem_mode,
            top_r=self.top_r,
            wrong_demo_info=wrong_info,
            train_global=self._train_global,
            ep_end_of_seg=self._ep_end_of_seg,
            rng_seed=rng_seed,
        )
        if mem_pair is None:
            b_exp_gpu = None
            v0_exp_gpu = None
            sc_exp_gpu = None
        else:
            exp_seg, exp_sc = mem_pair  # (M, R)
            idx_t = torch.from_numpy(exp_seg)
            b_exp_gpu = self._v100_b_fp16[idx_t].to(self.device, dtype=torch.float16).contiguous()   # (M, R, 4, 768)
            v0_exp_gpu = self._v100_v0_fp16[idx_t].to(self.device, dtype=torch.float16).contiguous() # (M, R, 2, 768)
            sc_exp_gpu = torch.from_numpy(exp_sc).to(self.device, dtype=torch.float32).contiguous()  # (M, R)

        return {
            "h_mem": h_mem_store.contiguous(),
            "b_mem": b_mem_store.contiguous(),
            "pre": (k_d, v_d),
            "b_exp": b_exp_gpu,
            "v0_exp": v0_exp_gpu,
            "exp_sc": sc_exp_gpu,
            "mask_slots": mask_slots,
        }

    def _preencode_all_prompts(self) -> None:
        clip_cache: Dict[str, torch.Tensor] = torch.load(EVAL_DEMO_CLIP_CACHE, map_location="cpu", weights_only=True)
        n_tasks = len(self.tasks)

        if self.prompt_mode in ("default", "no_demo"):
            for ti, task in enumerate(self.tasks):
                wrong_task = self.tasks[(ti + 1) % n_tasks]
                for di in range(DEFAULT_PROMPT_SLOTS):
                    ck = f"default/{task}/demo_{di}"
                    wck = f"default/{wrong_task}/demo_{di}"
                    self.prompt_memories[(ti, di)] = self._encode_one_prompt(
                        demo_key=ck, wrong_demo_key=wck, demo_feats=clip_cache[ck], rng_seed=280000 + ti * 100 + di
                    )
        elif self.prompt_mode == "shifted":
            for ti, task in enumerate(self.tasks):
                wrong_task = self.tasks[(ti + 1) % n_tasks]
                for di in range(DEFAULT_PROMPT_SLOTS):
                    src_di = SHIFT_OFFSET + di
                    ck = f"shifted/{task}/demo_{src_di}"
                    wck = f"shifted/{wrong_task}/demo_{src_di}"
                    self.prompt_memories[(ti, di)] = self._encode_one_prompt(
                        demo_key=ck, wrong_demo_key=wck, demo_feats=clip_cache[ck], rng_seed=281000 + ti * 100 + di
                    )
        elif self.prompt_mode == "oracle_gt":
            for ti, task in enumerate(self.tasks):
                wrong_task = self.tasks[(ti + 1) % n_tasks]
                # Gather all oracle_gt keys for this task
                prefix = f"oracle_gt/{task}/query_"
                keys = sorted(k for k in clip_cache.keys() if k.startswith(prefix))
                for ck in keys:
                    qi = int(ck.split("query_")[-1])
                    # Use default demo of wrong_task (always exists for every qi % 10!)
                    wck = f"default/{wrong_task}/demo_{qi % DEFAULT_PROMPT_SLOTS}"
                    self.prompt_memories[(ti, qi)] = self._encode_one_prompt(
                        demo_key=ck, wrong_demo_key=wck, demo_feats=clip_cache[ck], rng_seed=282000 + ti * 1000 + qi
                    )
        else:
            raise ValueError(f"Unsupported prompt_mode={self.prompt_mode!r}")

    @torch.inference_mode()
    def predict_batch(
        self,
        items: List[Tuple[int, int, int, int, np.ndarray]],
    ) -> List[Tuple[np.ndarray, float, float]]:
        B = len(items)
        rgbs = np.stack([it[4] for it in items], axis=0)  # (B, 2, 2, 128, 128, 3)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        q_feats = self.visual.encode_dual_camera_uint8(
            av,
            eh,
            convention="opengl",
            batch_size=B * 2,
            autocast_dtype=torch.float16 if self.device.type == "cuda" else None,
        )
        h_q = q_feats.reshape(B, 4, EMBED_DIM).float()

        mems = [self.prompt_memories[(it[0], it[1])] for it in items]
        M_max = max(m["h_mem"].shape[0] for m in mems)
        K = NUM_BEHAVIOR_TOKENS

        h_mem = torch.zeros((B, M_max, 4, EMBED_DIM), device=self.device, dtype=torch.float32)
        b_mem = torch.zeros((B, M_max, K, EMBED_DIM), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        k_batch = torch.zeros((B, M_max * K, EMBED_DIM), device=self.device, dtype=torch.float32)
        v_batch = torch.zeros((B, M_max * K, EMBED_DIM), device=self.device, dtype=torch.float32)

        has_mem = self.mem_mode != "none"
        if has_mem:
            R = self.top_r
            b_exp = torch.zeros((B, M_max, R, K, EMBED_DIM), device=self.device, dtype=torch.float32)
            v0_exp = torch.zeros((B, M_max, R, 2, EMBED_DIM), device=self.device, dtype=torch.float32)
            sc_exp = torch.zeros((B, M_max, R), device=self.device, dtype=torch.float32)
        else:
            b_exp = v0_exp = sc_exp = None

        for i, m in enumerate(mems):
            ml = m["h_mem"].shape[0]
            h_mem[i, :ml] = m["h_mem"]
            b_mem[i, :ml] = m["b_mem"]
            k_batch[i, : ml * K] = m["pre"][0]
            v_batch[i, : ml * K] = m["pre"][1]
            pad_mask[i, :ml] = False
            if has_mem:
                b_exp[i, :ml] = m["b_exp"].float()
                v0_exp[i, :ml] = m["v0_exp"].float()
                sc_exp[i, :ml] = m["exp_sc"]

        init_noises = []
        for it in items:
            gen = torch.Generator(device="cpu").manual_seed(int(it[2]))
            init_noises.append(torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=gen))
        z0 = torch.stack(init_noises, dim=0).to(self.device)

        override_slots = [it[3] for it in items]
        is_no_demo = self.force_no_demo or (self.prompt_mode == "no_demo") or all(s == -2 for s in override_slots)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            out = self.policy.predict_action(
                h_q=h_q,
                h_mem=h_mem,
                b_mem=b_mem,
                mem_pad_mask=pad_mask,
                b_exp=b_exp,
                v0_exp=v0_exp,
                exp_scores=sc_exp,
                precomputed_demo=(k_batch, v_batch),
                init_noise=z0,
                no_demo=is_no_demo,
                no_memory=(not has_mem),
            )

        # Accumulate server-side telemetry
        self._n_calls += B
        self._sum_mem_w += float(out["mem_attn_weight"].float().sum().item())
        self._sum_gate += float(out["gate_val"].float().sum().item())
        self._sum_rel_cond += float(out["rel_cond_delta"].float().sum().item())
        self._sum_eff_exp += float(out["eff_num_exp"].float().sum().item())

        act_10d = out["actions_10d"].float().cpu().numpy()
        exec_7d = extract_exec_actions(act_10d, exec_horizon=EXEC_HORIZON).astype(np.float32)
        w_np = out["weights"].float().cpu().numpy()

        results: List[Tuple[np.ndarray, float, float]] = []
        for i in range(B):
            if is_no_demo:
                arg_slot, max_w = -1.0, float(out["mem_attn_weight"][i].item())
            else:
                ml = mems[i]["h_mem"].shape[0]
                wi = w_np[i, :ml]
                arg_slot = float(np.argmax(wi))
                max_w = float(np.max(wi))
            results.append((exec_7d[i], arg_slot, max_w))
        return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--e28-run-key", type=str, default="s1b_e28_b_e27_tokens")
    p.add_argument("--prompt-mode", type=str, required=True, choices=("default", "shifted", "oracle_gt", "no_demo"))
    p.add_argument("--mask-mode", type=str, required=True, choices=("none", "step2_interact", "grasp_release_win", "all_interact"))
    p.add_argument("--mem-mode", type=str, required=True, choices=("none", "e27_blind", "e27_direct", "random", "wrong_task"))
    p.add_argument("--force-no-demo", action="store_true")
    p.add_argument("--top-r", type=int, default=4)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--coalesce-ms", type=float, default=4.0)
    p.add_argument("--telemetry-path", type=Path, default=None)
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E28CLBatchedEngine(
        e28_run_key=args.e28_run_key,
        prompt_mode=args.prompt_mode,
        mask_mode=args.mask_mode,
        mem_mode=args.mem_mode,
        force_no_demo=args.force_no_demo,
        top_r=args.top_r,
        device=device,
        use_bf16=not args.no_bf16,
        telemetry_path=args.telemetry_path,
    )
    atexit.register(engine.save_telemetry)

    def _handle_term(signum, frame):
        engine.save_telemetry()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    server = E21UnixServer(
        engine,
        args.socket,
        max_batch=args.max_batch,
        coalesce_ms=args.coalesce_ms,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
