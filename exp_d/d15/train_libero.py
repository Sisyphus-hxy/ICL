#!/usr/bin/env python3
"""D15 LIBERO Downstream Policy Trainer (Unmodified 37.54M D2CompactPolicy, Budget-Flexible).

Strictly inherits D13.2 / D2 downstream protocol (`seed=42`, `bs=256`, `lr=1.5e-4 -> 1e-5`,
`warmup=500`, `EMA=0.999`, pure diffusion loss `L_diff`, `H_pred=16`), generalized cleanly to
arbitrary nested action-label budgets (`pct010`, `pct020`) across all 3 frozen models
(`raw_125hz`, `d13_2_lam`, `d13_2_a`).

Key invariants:
  - ActionNormalizer fitted STRICTLY on the budget's training episodes only (zero U-budget/val/test leakage).
  - Non-budget training actions physically masked to NaN and never loaded into GPU memory.
  - Same-task cross-episode donor pool uses ALL other episodes of the same task inside the budget
    (no K=8 truncation at 20%, strictly uniform sampling, zero cross-budget leakage).
  - Prioritizes PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
  - Saves `best.pt` (lowest held-out val cross MSE10), `orig_step_{orig}.pt`, `best_upto_orig_step.pt`,
    `last_ema.pt`, `resume_latest.pt` (breakpoint resumable!), `metrics.json`, `val_gate.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.nn.attention import SDPBackend

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Prioritize PyTorch 2.8 cuDNN FlashAttention per server standard
import exp_d.d0_2_fix.policy as _d02_pol
_d02_pol._FLASH_SDPA_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

from e5.actions import ActionNormalizer
from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.policy import D2CompactPolicy
from exp_d.d2.train_policy import evaluate_validation_frozen

from exp_d.d15 import (
    ACTION_HORIZON,
    BUDGET_SPECS,
    CHAIN_CLIP_CACHE_DIR,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COND_PROJ_DIM,
    D15_MODELS,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXPECTED_POLICY_TRAINABLE_PARAMS,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    LIBERO_BENCHMARKS,
    MAX_PARAMS_LIMIT,
    MODEL_SPECS,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    TEMPORAL_STRIDE_S4,
    UNET_DOWN_DIMS,
    d15_libero_chunk_cache_path,
    ensure_dirs,
    policy_dir,
    split_manifest_path,
)


class D15LiberoBudgetBank:
    """GPU-resident LIBERO bank for any nested action-label budget (5%, 10%, 20%)."""

    def __init__(
        self,
        *,
        benchmark: str,
        budget: str,
        chunk_cache_path: Path,
        device: torch.device = torch.device("cuda:0"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        assert benchmark in LIBERO_BENCHMARKS
        self.benchmark = str(benchmark)
        self.budget = str(budget)
        self.chunk_cache_path = Path(chunk_cache_path)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)

        t0 = time.monotonic()
        mf = json.loads(split_manifest_path(benchmark).read_text())
        b_spec = mf["budgets"][budget]
        self.ep_id_base = int(mf["ep_id_base"])
        self.kept_train_episode_ids: List[int] = sorted(int(x) for x in b_spec["episode_indices"])
        self.val_episode_ids: List[int] = sorted(int(x) for x in mf["val_episode_indices"])
        self.by_task_budget: Dict[str, List[int]] = {
            k: sorted(int(x) for x in v) for k, v in b_spec["by_task"].items()
        }

        if benchmark == "combination":
            self.episodes = json.loads((COMBO_CLIP_CACHE_DIR / "episodes.json").read_text())
            act_offsets_all = np.load(COMBO_CLIP_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
            ep_lengths_20hz = np.load(COMBO_CLIP_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
            act_disk = np.load(COMBO_CLIP_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)
        else:
            self.episodes = json.loads((CHAIN_CLIP_CACHE_DIR / "episodes.json").read_text())
            ao_raw = np.load(CHAIN_CLIP_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
            act_offsets_all = ao_raw[:-1]
            ep_lengths_20hz = (ao_raw[1:] - ao_raw[:-1]).astype(np.int32)
            act_disk = np.load(CHAIN_CLIP_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)

        self.num_episodes = len(self.episodes)

        # Strict anti-leakage: discard all non-budget, non-val actions and fit ActionNormalizer ONLY on budget train!
        train_set = set(self.kept_train_episode_ids)
        val_set = set(self.val_episode_ids)
        assert not (train_set & val_set), "Train/val overlap detected!"

        budget_train_acts = np.concatenate(
            [act_disk[int(act_offsets_all[e]) : int(act_offsets_all[e]) + int(ep_lengths_20hz[e])] for e in self.kept_train_episode_ids],
            axis=0,
        )
        self.action_normalizer = ActionNormalizer.fit_from_train_actions_10d(budget_train_acts)
        assert np.allclose(
            self.action_normalizer.scale.numpy(),
            np.asarray(b_spec["action_normalizer_scale"], dtype=np.float32),
            atol=1e-5,
        ), "ActionNormalizer scale mismatch vs split manifest!"

        needed_eps = sorted(train_set | val_set)

        # 1. Load raw 4x4 query features for budget train + val onto GPU
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
        self.s4_feats, loc_gid = idx.load_episodes_to_gpu(
            [self.ep_id_base + e for e in needed_eps], device=device
        )

        # 2. Load frozen `(32, 768)` demo chunk latents for budget train + val onto GPU
        c_pl = torch.load(self.chunk_cache_path, map_location="cpu", weights_only=False)
        all_chunk_latents: torch.Tensor = c_pl["chunk_latents"]
        ep_chunk_spans: Dict[int, Tuple[int, int]] = c_pl["ep_chunk_spans"]

        total_needed_chunks = sum(int(ep_chunk_spans[self.ep_id_base + e][1]) for e in needed_eps)
        compact_chunks = torch.empty((total_needed_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)

        s4_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_episodes, dtype=np.int32)
        chunk_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        chunk_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)
        cur_a = 0
        cur_c = 0
        for ep in needed_eps:
            gid = self.ep_id_base + ep
            off_s4, len_s4 = loc_gid[gid]
            T20 = int(ep_lengths_20hz[ep])
            assert len_s4 == (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
            exp_m = (len_s4 + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4

            c_off_src, c_len_src = ep_chunk_spans[gid]
            assert int(c_len_src) == exp_m, f"Chunk len mismatch ep={ep}: {c_len_src} != {exp_m}"
            compact_chunks[cur_c : cur_c + exp_m] = all_chunk_latents[c_off_src : c_off_src + exp_m]
            chunk_offs[ep] = cur_c
            chunk_lens[ep] = exp_m
            cur_c += exp_m

            s4_offs[ep] = off_s4
            s4_lens[ep] = len_s4
            ep_lens_20[ep] = T20

            a_off = int(act_offsets_all[ep])
            compact_actions[cur_a : cur_a + T20] = act_disk[a_off : a_off + T20]
            act_offs_compact[ep] = cur_a
            cur_a += T20
        del c_pl, all_chunk_latents, act_disk

        self.demo_chunk_latents = compact_chunks.to(device)
        self.s4_offsets = torch.from_numpy(s4_offs).to(device)
        self.s4_lengths = torch.from_numpy(s4_lens.astype(np.int64)).to(device)
        self.chunk_offsets = torch.from_numpy(chunk_offs).to(device)
        self.chunk_lengths = torch.from_numpy(chunk_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        # 3. Same-task cross-episode donor pool strictly inside the budget (NO K=8 truncation!)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for t, ep_list in self.by_task_budget.items():
            for q in ep_list:
                others = np.array([d for d in ep_list if d != q], dtype=np.int32)
                assert len(others) >= 1 and all(int(d) in train_set for d in others)
                self.train_cross_donors[q] = others
        assert set(self.train_cross_donors.keys()) == train_set

        # 4. Stride-4 train & val starts (val pairing 100% identical to D2/D13.2!)
        tr_ep_l, tr_k_l = [], []
        for ep in self.kept_train_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            tr_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            tr_k_l.append(ks)
        self.train_episodes = np.concatenate(tr_ep_l)
        self.train_ks = np.concatenate(tr_k_l)

        val_ep_l, val_k_l = [], []
        for ep in self.val_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            val_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            val_k_l.append(ks)
        self.val_episodes = np.concatenate(val_ep_l)
        self.val_ks = np.concatenate(val_k_l)

        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in self.val_episode_ids:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        val_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.array(eps_t, dtype=np.int32)
            for ep in eps_t:
                val_cross_donors[ep] = arr[arr != ep]

        self.val_valid_cross_mask = np.array([int(ep) in val_cross_donors for ep in self.val_episodes], dtype=bool)
        n_v = len(self.val_episodes)
        self.val_cross_a = np.full(n_v, -1, dtype=np.int32)
        self.val_wrong_demos = np.full(n_v, -1, dtype=np.int32)
        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(i + 1) % len(val_tasks)] for i, t in enumerate(val_tasks)}
        vrng = np.random.default_rng(12345)
        for i in range(n_v):
            ep = int(self.val_episodes[i])
            pool = val_cross_donors.get(ep)
            if pool is not None and len(pool) > 0:
                self.val_cross_a[i] = int(pool[vrng.integers(0, len(pool))])
            wpool = by_task_val[task_next[self.episodes[ep]["task"]]]
            self.val_wrong_demos[i] = int(wpool[vrng.integers(0, len(wpool))])

        valid_raw = np.flatnonzero(self.val_valid_cross_mask)
        perm_rng = np.random.default_rng(202630)
        self._val_eval_order = valid_raw[perm_rng.permutation(len(valid_raw))]

        vram_gb = (self.s4_feats.nbytes + self.demo_chunk_latents.nbytes + self.actions_10d.nbytes) / 1e9
        print(
            f"[D15LiberoBank:{benchmark}/{budget}] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_episode_ids)} s4_starts={len(self.train_episodes):,} | "
            f"val_eps={len(self.val_episode_ids)} val_starts={len(self._val_eval_order):,} | "
            f"VRAM={vram_gb:.2f} GB",
            flush=True,
        )

    def num_train_samples(self) -> int:
        return len(self.train_episodes)

    def num_val_cross_samples(self) -> int:
        return len(self._val_eval_order)

    def _gather_batch(self, q_eps: np.ndarray, q_ks: np.ndarray, demo_eps: np.ndarray) -> Dict[str, torch.Tensor]:
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        q_off = self.s4_offsets[q_ep_t]
        k_prev = (q_k_t - 1).clamp_min(0)
        obs_4x4 = torch.stack([self.s4_feats[q_off + k_prev], self.s4_feats[q_off + q_k_t]], dim=1).float()

        d_c_offs = self.chunk_offsets[d_ep_t]
        d_c_lens = self.chunk_lengths[d_ep_t]
        M_max = int(d_c_lens.max().item())
        m_pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        chunk_pad_mask = m_pos >= d_c_lens[:, None]
        safe_m = torch.minimum(m_pos, (d_c_lens - 1)[:, None])
        precomputed_demo_768 = self.demo_chunk_latents[d_c_offs[:, None] + safe_m].float()
        precomputed_demo_768 = precomputed_demo_768.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)

        a_off = self.action_offsets[q_ep_t]
        q_len20 = self.ep_lengths_20hz[q_ep_t]
        t20 = q_k_t * TEMPORAL_STRIDE_S4
        a_steps = torch.minimum(t20[:, None] + self._act_offs[None, :], (q_len20 - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "obs_4x4": obs_4x4,
            "precomputed_demo_768": precomputed_demo_768,
            "chunk_pad_mask": chunk_pad_mask,
            "actions_10d": actions_10d,
        }

    def sample_epoch_schedule(self, pass_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng([self.seed, int(pass_idx), 6262])
        n = len(self.train_episodes)
        order = rng.permutation(n)
        eps = self.train_episodes[order]
        is_self = rng.random(n) < self.self_ratio
        demos = np.empty(n, dtype=np.int32)
        for i in range(n):
            ep = int(eps[i])
            if is_self[i] or (ep not in self.train_cross_donors):
                demos[i] = ep
            else:
                pool = self.train_cross_donors[ep]
                demos[i] = int(pool[rng.integers(0, len(pool))])
        return order, demos, is_self

    def iter_fixed_step_batches(
        self,
        total_steps: int,
        batch_size: int,
        *,
        start_step: int = 0,
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        step = 0
        pass_idx = 0
        while step < total_steps:
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            n_full = len(order) // batch_size
            if step + n_full <= start_step:
                step += n_full
                pass_idx += 1
                continue
            for b in range(n_full):
                if step >= total_steps:
                    break
                step += 1
                if step <= start_step:
                    continue
                lo = b * batch_size
                hi = lo + batch_size
                idx = order[lo:hi]
                batch = self._gather_batch(self.train_episodes[idx], self.train_ks[idx], demos[lo:hi])
                yield step, pass_idx, batch
            pass_idx += 1

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int,
        *,
        max_samples: Optional[int] = None,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        valid_idx = self._val_eval_order
        if max_samples is not None:
            valid_idx = valid_idx[: min(int(max_samples), len(valid_idx))]
        if mode == "cross_a":
            demos = self.val_cross_a[valid_idx]
        elif mode == "self":
            demos = self.val_episodes[valid_idx]
        elif mode == "wrong_demo":
            demos = self.val_wrong_demos[valid_idx]
        else:
            raise ValueError(f"Unknown val mode={mode!r}")

        for lo in range(0, len(valid_idx), batch_size):
            hi = min(lo + batch_size, len(valid_idx))
            idx = valid_idx[lo:hi]
            yield self._gather_batch(self.val_episodes[idx], self.val_ks[idx], demos[lo:hi])


def _save_policy_ckpt(
    path: Path,
    *,
    policy: D2CompactPolicy,
    model: str,
    budget: str,
    eval_idx: int,
    global_step: int,
    pass_idx: int,
    config: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload = {
        "stage": f"d15_downstream_{model}_{budget}",
        "arch_key": f"D2_Compact32_{model}",
        "budget": str(budget),
        "eval_idx": int(eval_idx),
        "global_step": int(global_step),
        "pass_idx": int(pass_idx),
        "action_normalizer": {
            "scale": policy.action_normalizer.scale.detach().cpu(),
            "offset": policy.action_normalizer.offset.detach().cpu(),
        },
        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "config": config,
        "val_metrics": val_metrics,
    }
    atomic_torch_save(payload, path)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=D15_MODELS)
    p.add_argument("--benchmark", type=str, required=True, choices=LIBERO_BENCHMARKS)
    p.add_argument("--budget", type=str, required=True, choices=("pct010", "pct020"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = policy_dir(args.benchmark, args.budget, args.model, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[D15 LIBERO Train] Skipping completed {args.benchmark}/{args.budget}/{args.model}", flush=True)
        return

    bspec = BUDGET_SPECS[args.benchmark][args.budget]
    total_steps = int(bspec["total_steps"])
    orig_steps = int(bspec["orig_steps"])
    val_every = int(bspec["val_every"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    cc_path = d15_libero_chunk_cache_path(args.model, args.seed)
    assert cc_path.is_file(), f"Missing D15 frozen chunk cache: {cc_path}"

    t_start = time.monotonic()
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    seed_everything(args.seed)
    bank = D15LiberoBudgetBank(
        benchmark=args.benchmark,
        budget=args.budget,
        chunk_cache_path=cc_path,
        device=device,
        self_ratio=DEFAULT_SELF_RATIO,
        seed=args.seed,
    )

    seed_everything(args.seed + 100)
    policy = D2CompactPolicy(
        action_normalizer=bank.action_normalizer,
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=DEFAULT_DROPOUT,
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    ).to(device)
    param_summary = policy.parameter_summary()
    assert int(param_summary["total_trainable"]) == EXPECTED_POLICY_TRAINABLE_PARAMS, (
        f"Param count mismatch: {param_summary['total_trainable']} != {EXPECTED_POLICY_TRAINABLE_PARAMS}"
    )

    seed_everything(args.seed + 1000)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    warmup_steps = min(DEFAULT_WARMUP_STEPS, max(1, total_steps // 10))
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=DEFAULT_LR,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / DEFAULT_LR,
    )
    ema = EMAModel(
        trainable_params,
        decay=DEFAULT_EMA_DECAY,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "d15",
        "model": args.model,
        "label": MODEL_SPECS[args.model]["label"],
        "benchmark": args.benchmark,
        "budget": args.budget,
        "chunk_cache_path": str(cc_path.resolve()),
        "encoder_ckpt_path": str(MODEL_SPECS[args.model]["encoder_ckpt"] or ""),
        "policy_seed": int(args.seed),
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts_s4": int(bank.num_train_samples()),
        "num_val_episodes": len(bank.val_episode_ids),
        "num_val_starts": int(bank.num_val_cross_samples()),
        "total_steps": total_steps,
        "orig_steps": orig_steps,
        "val_every_steps": val_every,
        "batch_size": int(args.batch_size),
        "lr": float(DEFAULT_LR),
        "min_lr": float(DEFAULT_MIN_LR),
        "warmup_steps": int(warmup_steps),
        "weight_decay": float(DEFAULT_WEIGHT_DECAY),
        "grad_clip": float(DEFAULT_GRAD_CLIP),
        "ema_decay": float(DEFAULT_EMA_DECAY),
        "self_ratio": float(DEFAULT_SELF_RATIO),
        "dropout": float(DEFAULT_DROPOUT),
        "trainable_params": int(param_summary["total_trainable"]),
        "device_name": dev_name,
    }
    atomic_write_json(config, out_dir / "config.json")

    # Breakpoint resume support
    resume_path = out_dir / "resume_latest.pt"
    start_step = 0
    eval_idx = 0
    best_val_mse = float("inf")
    best_step = 0
    best_eval_idx = 0
    best_val_snapshot: Dict[str, Any] = {}
    best_orig_mse = float("inf")
    best_orig_step = 0
    history: List[Dict[str, Any]] = []

    if resume_path.is_file() and not args.overwrite:
        r_pl = torch.load(resume_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(r_pl["policy_state_dict"], strict=True)
        optimizer.load_state_dict(r_pl["optimizer_state_dict"])
        scheduler.load_state_dict(r_pl["scheduler_state_dict"])
        ema.load_state_dict(r_pl["ema_state_dict"])
        start_step = int(r_pl["global_step"])
        eval_idx = int(r_pl["eval_idx"])
        best_val_mse = float(r_pl["best_val_mse"])
        best_step = int(r_pl["best_step"])
        best_eval_idx = int(r_pl["best_eval_idx"])
        best_val_snapshot = dict(r_pl["best_val_snapshot"])
        best_orig_mse = float(r_pl.get("best_orig_mse", float("inf")))
        best_orig_step = int(r_pl.get("best_orig_step", 0))
        history = list(r_pl["history"])
        print(
            f"[D15 LIBERO Train:{args.benchmark}/{args.budget}/{args.model}] "
            f"RESUMED from step={start_step}/{total_steps} (best={best_val_mse:.5f}@{best_step})",
            flush=True,
        )

    print(
        f"[D15 LIBERO Train:{args.benchmark}/{args.budget}/{args.model}] "
        f"trainable={param_summary['total_trainable']/1e6:.2f}M eps={len(bank.kept_train_episode_ids)} "
        f"steps={start_step}->{total_steps} (orig={orig_steps}) val_every={val_every} dev={dev_name}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    acc_loss = 0.0
    acc_n = 0
    t_win = time.monotonic()

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
        total_steps, args.batch_size, start_step=start_step
    ):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy(
                obs_4x4=batch["obs_4x4"],
                precomputed_demo_768=batch["precomputed_demo_768"],
                chunk_pad_mask=batch["chunk_pad_mask"],
                actions_10d=batch["actions_10d"],
                need_weights=False,
            )
            loss = out["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        acc_loss += float(loss.item())
        acc_n += 1

        is_val_step = (
            (global_step % val_every == 0)
            or (global_step == orig_steps)
            or (global_step == total_steps)
        )

        if (global_step % args.log_every == 0) and not is_val_step:
            dt = max(time.monotonic() - t_win, 1e-6)
            print(
                f"[D15:{args.benchmark}/{args.budget}/{args.model}] step={global_step}/{total_steps} "
                f"(pass {pass_idx}) loss={acc_loss/acc_n:.5f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"({acc_n/dt:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )

        if is_val_step:
            eval_idx += 1
            train_sec = time.monotonic() - t_win
            it_per_sec = acc_n / max(train_sec, 1e-6)
            t_val = time.monotonic()
            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)

            val_metrics = evaluate_validation_frozen(
                policy,
                bank,
                batch_size=min(128, args.batch_size),
                ddim_max_samples=DEFAULT_VAL_DDIM_SAMPLES,
                val_seed=DEFAULT_VAL_SEED,
                use_bf16=True,
            )
            val_sec = time.monotonic() - t_val
            cur_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
            is_best = cur_mse < best_val_mse
            if is_best:
                best_val_mse = cur_mse
                best_step = global_step
                best_eval_idx = eval_idx
                best_val_snapshot = val_metrics
                _save_policy_ckpt(
                    out_dir / "best.pt",
                    policy=policy,
                    model=args.model,
                    budget=args.budget,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    val_metrics=val_metrics,
                )
            if global_step <= orig_steps and cur_mse < best_orig_mse:
                best_orig_mse = cur_mse
                best_orig_step = global_step
                _save_policy_ckpt(
                    out_dir / "best_upto_orig_step.pt",
                    policy=policy,
                    model=args.model,
                    budget=args.budget,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    val_metrics=val_metrics,
                )
            if global_step == orig_steps:
                _save_policy_ckpt(
                    out_dir / f"orig_step_{orig_steps}.pt",
                    policy=policy,
                    model=args.model,
                    budget=args.budget,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    val_metrics=val_metrics,
                )
            if global_step == total_steps:
                _save_policy_ckpt(
                    out_dir / "last_ema.pt",
                    policy=policy,
                    model=args.model,
                    budget=args.budget,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    val_metrics=val_metrics,
                )

            for p_param, b_param in zip(trainable_params, backup):
                p_param.data.copy_(b_param)
            policy.train()

            peak_vram_gib = (
                torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            )
            tr_act = acc_loss / max(acc_n, 1)
            history.append(
                {
                    "eval_idx": eval_idx,
                    "global_step": global_step,
                    "pass_idx": pass_idx,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(it_per_sec, 2),
                    "val_sec": round(val_sec, 1),
                    "peak_vram_gib": round(peak_vram_gib, 2),
                    "train_action_loss": tr_act,
                    "is_best": is_best,
                    "val": val_metrics,
                }
            )
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_eval_idx": best_eval_idx,
                    "best_val_cross_mse10": best_val_mse,
                    "best_val": best_val_snapshot,
                    "best_upto_orig_step": best_orig_step,
                    "best_upto_orig_mse10": best_orig_mse,
                    "peak_vram_gib": round(peak_vram_gib, 2),
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            if global_step < total_steps:
                atomic_torch_save(
                    {
                        "global_step": global_step,
                        "eval_idx": eval_idx,
                        "best_val_mse": best_val_mse,
                        "best_step": best_step,
                        "best_eval_idx": best_eval_idx,
                        "best_val_snapshot": best_val_snapshot,
                        "best_orig_mse": best_orig_mse,
                        "best_orig_step": best_orig_step,
                        "history": history,
                        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "ema_state_dict": ema.state_dict(),
                    },
                    resume_path,
                )

            print(
                f"[D15 Val:{args.benchmark}/{args.budget}/{args.model}] step={global_step}/{total_steps} "
                f"({it_per_sec:.2f} it/s) cross={cur_mse:.5f} W/C={val_metrics['wrong_demo_ratio']:.3f}x "
                f"ND/C={val_metrics['no_demo_ratio']:.3f}x sink={val_metrics['losses']['sink_mass']:.4f} "
                f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"{'*BEST*' if is_best else ''} ({time.monotonic()-t_start:.0f}s)",
                flush=True,
            )
            acc_loss = 0.0
            acc_n = 0
            t_win = time.monotonic()

    # Clean up resume file once training completes cleanly
    if resume_path.is_file():
        resume_path.unlink(missing_ok=True)

    # Reader diagnostics + Gate 2 summary on best.pt
    best_pl = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    policy.load_state_dict(best_pl["policy_state_dict"], strict=True)
    bc = next(bank.iter_val_batches("cross_a", 64, max_samples=64))
    diag = policy.diagnose_reader(
        obs_4x4=bc["obs_4x4"],
        precomputed_demo_768=bc["precomputed_demo_768"],
        chunk_pad_mask=bc["chunk_pad_mask"],
        actions_10d=bc["actions_10d"],
    )
    atomic_write_json(diag, out_dir / "reader_diagnostics.json")

    best_sink = float(best_val_snapshot["losses"]["sink_mass"])
    best_wr = float(best_val_snapshot["wrong_demo_ratio"])
    best_ndr = float(best_val_snapshot["no_demo_ratio"])
    gate2 = {
        "model": args.model,
        "benchmark": args.benchmark,
        "budget": args.budget,
        "best_step": best_step,
        "best_upto_orig_step": best_orig_step,
        "best_val_cross_mse10": round(best_val_mse, 5),
        "best_upto_orig_mse10": round(best_orig_mse, 5),
        "val_sink_mass": round(best_sink, 4),
        "wrong_demo_ratio": round(best_wr, 4),
        "no_demo_ratio": round(best_ndr, 4),
        "val_sink_ok": best_sink <= GATE_DOWNSTREAM_VAL_SINK_MAX,
        "wrong_cross_ok": best_wr >= GATE_DOWNSTREAM_WRONG_CROSS_MIN,
        "passed": (best_sink <= GATE_DOWNSTREAM_VAL_SINK_MAX) and (best_wr >= GATE_DOWNSTREAM_WRONG_CROSS_MIN),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    atomic_write_json(gate2, out_dir / "val_gate.json")
    print(f"[D15 LIBERO DONE] {args.benchmark}/{args.budget}/{args.model} | {gate2}", flush=True)


if __name__ == "__main__":
    main()
