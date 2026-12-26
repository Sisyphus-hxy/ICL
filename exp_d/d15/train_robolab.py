#!/usr/bin/env python3
"""D15 RoboLab Downstream Policy Trainer (Unmodified 38.47M DroidCompactPolicy, Budget-Flexible).

Strictly inherits D13.2 / D13 RoboLab downstream protocol (`seed=42`, `bs=256`, `lr=1.5e-4 -> 1e-5`,
`warmup=500`, `EMA=0.999`, pure diffusion loss `L_diff`, `H_pred=16`, `H_exec=12`), generalized to
strictly nested per-task budgets (`d10` = 10 demos/task, `d05` = 5 demos/task) across all 3 frozen
encoders (`raw_125hz`, `d13_2_lam`, `d13_2_a`).

Key invariants:
  - Action & proprio normalizers fitted STRICTLY on the budget's training episodes only.
  - Non-budget training episodes never enter training queries, donor pools, or normalizer stats.
  - Shared 90-episode held-out validation set (10 tasks x 9 demos) identical to D13.2.
  - Prioritizes PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
  - Dense validation (`val_every=1,000`) enables uniform early-stopping best-checkpoint selection
    across all 3 models to prevent low-data overfitting while also saving `orig_step_20000.pt`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import torch
from torch.nn.attention import SDPBackend

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d0_2_fix.policy as _d02_pol
_d02_pol._FLASH_SDPA_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d13.robolab.policy import DroidCompactPolicy, LinearNormalizerND
from exp_d.d13.robolab.train_policy import evaluate_validation_droid

from exp_d.d15 import (
    BUDGET_SPECS,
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
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    EXPECTED_DROID_POLICY_PARAMS,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    MODEL_SPECS,
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_PROPRIO_DIM,
    ROBOLAB_STRIDE_5HZ,
    SHARED_ROBOLAB_P4X4_BANK,
    ensure_dirs,
    policy_dir,
    split_manifest_path,
)


class D15RoboLabBudgetBank:
    """GPU-resident RoboLab bank strictly filtered to a nested action-label budget (`d05`, `d10`, `d30`)."""

    def __init__(
        self,
        *,
        budget: str,
        chunk_cache_path: Path,
        p4x4_bank_path: Path = SHARED_ROBOLAB_P4X4_BANK,
        device: torch.device = torch.device("cuda:0"),
        seed: int = DEFAULT_SEED,
        self_ratio: float = DEFAULT_SELF_RATIO,
        action_horizon: int = ROBOLAB_ACTION_HORIZON,
    ):
        t0 = time.monotonic()
        self.budget = str(budget)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.self_ratio = float(self_ratio)
        self.action_horizon = int(action_horizon)

        mf = json.loads(split_manifest_path("robolab").read_text())
        b_spec = mf["budgets"][budget]
        self.kept_train_eps: List[int] = sorted(int(x) for x in b_spec["episode_indices"])
        self.kept_train_set = set(self.kept_train_eps)
        self.val_eps: List[int] = sorted(int(x) for x in mf["val_episode_indices"])
        self.val_set = set(self.val_eps)
        assert not (self.kept_train_set & self.val_set), "RoboLab train/val overlap!"

        p_pl = torch.load(Path(p4x4_bank_path), map_location="cpu", weights_only=False)
        c_pl = torch.load(Path(chunk_cache_path), map_location="cpu", weights_only=False)

        self.manifest: Dict[str, Any] = p_pl["manifest"]
        self.episodes: List[Dict[str, Any]] = self.manifest["episodes"]
        self.ep_by_id: Dict[int, Dict[str, Any]] = {int(r["ep_id"]): r for r in self.episodes}
        self.tasks: List[str] = list(self.manifest["tasks"])
        self.num_eps = len(self.episodes)

        # Load compact bank on GPU (~400 MB VRAM total)
        self.patches_s3 = p_pl["patches_s3"].to(self.device, dtype=torch.float16, non_blocking=True)
        self.states_15hz = p_pl["states_15hz"].to(self.device, dtype=torch.float32, non_blocking=True)
        self.actions_tgt_15hz = p_pl["actions_tgt_15hz"].to(self.device, dtype=torch.float32, non_blocking=True)
        self.chunk_latents = c_pl["chunk_latents"].to(self.device, dtype=torch.float16, non_blocking=True)

        self.s3_offsets = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.s3_lengths = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.raw_offsets = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.raw_lengths = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.chunk_offsets = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.chunk_lengths = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)

        for eid in range(self.num_eps):
            so, sl = p_pl["ep_s3_spans"][eid]
            ro, rl = p_pl["ep_raw_spans"][eid]
            co, cl = c_pl["ep_chunk_spans"][eid]
            self.s3_offsets[eid] = int(so)
            self.s3_lengths[eid] = int(sl)
            self.raw_offsets[eid] = int(ro)
            self.raw_lengths[eid] = int(rl)
            self.chunk_offsets[eid] = int(co)
            self.chunk_lengths[eid] = int(cl)

        # Strict budget-filtered train pools & exact shared val pools
        self.train_eps_by_task: Dict[str, List[int]] = {
            t: sorted(int(x) for x in b_spec["by_task"][t]) for t in self.tasks
        }
        self.val_eps_by_task: Dict[str, List[int]] = {t: [] for t in self.tasks}
        for eid in self.val_eps:
            tn = str(self.ep_by_id[eid]["task"])
            self.val_eps_by_task[tn].append(eid)

        # Build query starts: dense 15Hz for kept train eps, stride-3 (5Hz) for exact shared val eps
        tr_eps, tr_ts = [], []
        va_eps, va_ts = [], []
        for r in self.episodes:
            eid = int(r["ep_id"])
            T = int(r["length"])
            if eid in self.kept_train_set:
                for t in range(0, T, 1):
                    tr_eps.append(eid)
                    tr_ts.append(t)
            elif eid in self.val_set:
                for t in range(0, T, ROBOLAB_STRIDE_5HZ):
                    va_eps.append(eid)
                    va_ts.append(t)

        self.train_q_eps = np.asarray(tr_eps, dtype=np.int64)
        self.train_q_ts = np.asarray(tr_ts, dtype=np.int64)
        self.val_q_eps = np.asarray(va_eps, dtype=np.int64)
        self.val_q_ts = np.asarray(va_ts, dtype=np.int64)

        # Deterministic validation pairing (bit-exact match with D13 RoboLabFrozenChunkBank!)
        vrng = np.random.default_rng(12345)
        n_val = len(self.val_q_eps)
        self.val_cross_demos = np.zeros(n_val, dtype=np.int64)
        self.val_wrong_demos = np.zeros(n_val, dtype=np.int64)
        for i in range(n_val):
            qe = int(self.val_q_eps[i])
            tn = str(self.ep_by_id[qe]["task"])
            same_pool = [e for e in self.val_eps_by_task[tn] if e != qe] or self.val_eps_by_task[tn]
            self.val_cross_demos[i] = int(same_pool[vrng.integers(0, len(same_pool))])
            cfp = self.ep_by_id[qe].get("cf_partner")
            if cfp and len(self.val_eps_by_task.get(cfp, [])) > 0:
                w_pool = self.val_eps_by_task[cfp]
            else:
                other_ts = [ot for ot in self.tasks if ot != tn and len(self.val_eps_by_task[ot]) > 0]
                ot = other_ts[vrng.integers(0, len(other_ts))]
                w_pool = self.val_eps_by_task[ot]
            self.val_wrong_demos[i] = int(w_pool[vrng.integers(0, len(w_pool))])
        self._val_order = vrng.permutation(n_val)

        # Fit 8D delta action & 8D proprio normalizers STRICTLY on kept budget train episodes!
        self.action_normalizer, self.proprio_normalizer = self._fit_budget_normalizers(p_pl)
        assert np.allclose(
            self.action_normalizer.scale.numpy(),
            np.asarray(b_spec["action_normalizer_scale"], dtype=np.float32),
            atol=1e-5,
        ), "RoboLab action normalizer mismatch vs manifest!"
        assert np.allclose(
            self.proprio_normalizer.scale.numpy(),
            np.asarray(b_spec["proprio_normalizer_scale"], dtype=np.float32),
            atol=1e-5,
        ), "RoboLab proprio normalizer mismatch vs manifest!"

        print(
            f"[D15RoboLabBank:{budget}] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_eps)} starts={len(self.train_q_eps):,} | "
            f"val_eps={len(self.val_eps)} val_starts={len(self.val_q_eps):,}",
            flush=True,
        )

    def _fit_budget_normalizers(self, p_pl: Dict[str, Any]) -> Tuple[LinearNormalizerND, LinearNormalizerND]:
        st_cpu = p_pl["states_15hz"].numpy()
        at_cpu = p_pl["actions_tgt_15hz"].numpy()
        deltas_all: List[np.ndarray] = []
        props_all: List[np.ndarray] = []
        H = self.action_horizon
        for eid in self.kept_train_eps:
            ro, rl = p_pl["ep_raw_spans"][eid]
            st_ep = st_cpu[ro : ro + rl]
            at_ep = at_cpu[ro : ro + rl]
            props_all.append(st_ep)
            for t in range(0, rl, 3):
                idx = np.minimum(t + np.arange(H), rl - 1)
                a = at_ep[idx].copy()
                a[:, :7] = a[:, :7] - st_ep[t, :7][None, :]
                deltas_all.append(a)
        a_norm = LinearNormalizerND.fit_minmax(np.concatenate(deltas_all, axis=0), fixed_unit_cols=(7,), clip_q=(0.1, 99.9))
        p_norm = LinearNormalizerND.fit_minmax(np.concatenate(props_all, axis=0), fixed_unit_cols=(7,), clip_q=(0.1, 99.9))
        return a_norm, p_norm

    def _gather_batch(self, q_eps: np.ndarray, q_ts: np.ndarray, d_eps: np.ndarray) -> Dict[str, torch.Tensor]:
        dev = self.device
        qe_t = torch.from_numpy(q_eps).to(dev, dtype=torch.long)
        qt_t = torch.from_numpy(q_ts).to(dev, dtype=torch.long)
        de_t = torch.from_numpy(d_eps).to(dev, dtype=torch.long)

        s3_off = self.s3_offsets[qe_t]
        s3_len = self.s3_lengths[qe_t]
        cur_s3 = (qt_t // ROBOLAB_STRIDE_5HZ).clamp_max(s3_len - 1)
        prev_s3 = (cur_s3 - 1).clamp_min(0)
        obs_4x4 = torch.stack([self.patches_s3[s3_off + prev_s3], self.patches_s3[s3_off + cur_s3]], dim=1).float()

        r_off = self.raw_offsets[qe_t]
        r_len = self.raw_lengths[qe_t]
        q_cur_idx = r_off + qt_t.clamp_max(r_len - 1)
        proprio_8d = self.states_15hz[q_cur_idx]

        h_steps = torch.arange(self.action_horizon, device=dev, dtype=torch.long)[None, :]
        act_local = (qt_t[:, None] + h_steps).clamp_max(r_len[:, None] - 1)
        act_abs = self.actions_tgt_15hz[r_off[:, None] + act_local]
        actions_8d = act_abs.clone()
        actions_8d[:, :, :7] = act_abs[:, :, :7] - proprio_8d[:, None, :7]

        c_off = self.chunk_offsets[de_t]
        c_len = self.chunk_lengths[de_t]
        M_max = int(c_len.max().item())
        m_arange = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        pad_mask = m_arange >= c_len[:, None]
        safe_m = m_arange.clamp_max(c_len[:, None] - 1)
        demo_768 = self.chunk_latents[c_off[:, None] + safe_m].float()

        return {
            "obs_4x4": obs_4x4,
            "proprio_8d": proprio_8d,
            "actions_8d": actions_8d,
            "precomputed_demo_768": demo_768,
            "chunk_pad_mask": pad_mask,
        }

    def sample_train_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        idx = rng.integers(0, len(self.train_q_eps), size=batch_size)
        q_eps = self.train_q_eps[idx]
        q_ts = self.train_q_ts[idx]
        d_eps = np.empty_like(q_eps)
        is_self = rng.random(batch_size) < self.self_ratio
        for i in range(batch_size):
            qe = int(q_eps[i])
            if is_self[i]:
                d_eps[i] = qe
            else:
                tn = str(self.ep_by_id[qe]["task"])
                pool = self.train_eps_by_task[tn]
                cand = pool[rng.integers(0, len(pool))]
                while cand == qe:
                    cand = pool[rng.integers(0, len(pool))]
                d_eps[i] = cand
        return self._gather_batch(q_eps, q_ts, d_eps)

    def num_val_samples(self) -> int:
        return len(self.val_q_eps)

    def iter_val_batches(self, mode: str, batch_size: int, max_samples: int = 1024) -> Iterator[Dict[str, torch.Tensor]]:
        assert mode in ("cross", "self", "wrong_demo")
        n = min(int(max_samples), len(self._val_order))
        order = self._val_order[:n]
        for s in range(0, n, batch_size):
            sl = order[s : s + batch_size]
            qe = self.val_q_eps[sl]
            qt = self.val_q_ts[sl]
            if mode == "cross":
                de = self.val_cross_demos[sl]
            elif mode == "self":
                de = qe
            else:
                de = self.val_wrong_demos[sl]
            yield self._gather_batch(qe, qt, de)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=D15_MODELS)
    p.add_argument("--budget", type=str, required=True, choices=("d05", "d10"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = policy_dir("robolab", args.budget, args.model, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[D15 RoboLab Train] Skipping completed robolab/{args.budget}/{args.model}", flush=True)
        return

    bspec = BUDGET_SPECS["robolab"][args.budget]
    total_steps = int(bspec["total_steps"])
    orig_steps = int(bspec["orig_steps"])
    val_every = int(bspec["val_every"])

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    cc_path = Path(MODEL_SPECS[args.model]["robolab_chunk_cache"])
    assert cc_path.is_file(), f"Missing RoboLab chunk cache: {cc_path}"

    bank = D15RoboLabBudgetBank(
        budget=args.budget,
        chunk_cache_path=cc_path,
        device=device,
        seed=args.seed,
        self_ratio=DEFAULT_SELF_RATIO,
    )
    policy = DroidCompactPolicy(
        action_normalizer=bank.action_normalizer,
        proprio_normalizer=bank.proprio_normalizer,
        dropout=DEFAULT_DROPOUT,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
    ).to(device)
    n_params = policy.total_trainable_params()
    assert n_params == EXPECTED_DROID_POLICY_PARAMS, (
        f"DroidCompactPolicy param mismatch: {n_params:,} != {EXPECTED_DROID_POLICY_PARAMS:,}"
    )

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    ema = EMAModel(trainable_params, decay=DEFAULT_EMA_DECAY, min_decay=0.0, update_after_step=0, foreach=True)
    opt = torch.optim.AdamW(
        trainable_params, lr=DEFAULT_LR, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=DEFAULT_WEIGHT_DECAY
    )
    sched = get_cosine_schedule_with_min_ratio(
        opt,
        num_warmup_steps=DEFAULT_WARMUP_STEPS,
        num_training_steps=total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / DEFAULT_LR,
    )

    config = {
        "experiment": "d15",
        "model": args.model,
        "label": MODEL_SPECS[args.model]["label"],
        "benchmark": "robolab",
        "budget": args.budget,
        "demos_per_task": int(bspec["demos_per_task"]),
        "num_train_episodes": len(bank.kept_train_eps),
        "num_train_starts_15hz": int(len(bank.train_q_eps)),
        "num_val_episodes": len(bank.val_eps),
        "seed": int(args.seed),
        "total_steps": total_steps,
        "orig_steps": orig_steps,
        "val_every": val_every,
        "batch_size": int(args.batch_size),
        "lr": float(DEFAULT_LR),
        "min_lr": float(DEFAULT_MIN_LR),
        "trainable_params": int(n_params),
        "action_dim": ROBOLAB_ACTION_DIM,
        "proprio_dim": ROBOLAB_PROPRIO_DIM,
        "action_horizon": ROBOLAB_ACTION_HORIZON,
        "tasks": bank.tasks,
        "p4x4_bank": str(SHARED_ROBOLAB_P4X4_BANK),
        "chunk_cache": str(cc_path),
    }
    atomic_write_json(config, out_dir / "config.json")

    rng = np.random.default_rng(args.seed + 777)
    resume_path = out_dir / "resume_latest.pt"
    start_step = 0
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    if resume_path.is_file() and not args.overwrite:
        r_pl = torch.load(resume_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(r_pl["policy_state_dict"], strict=True)
        opt.load_state_dict(r_pl["optimizer_state_dict"])
        sched.load_state_dict(r_pl["scheduler_state_dict"])
        ema.load_state_dict(r_pl["ema_state_dict"])
        rng.bit_generator.state = r_pl["rng_state"]
        start_step = int(r_pl["step"])
        best_mse = float(r_pl["best_mse"])
        best_step = int(r_pl["best_step"])
        best_val = dict(r_pl["best_val"])
        history = list(r_pl["history"])
        print(
            f"[D15 RoboLab Train:{args.budget}/{args.model}] RESUMED from step={start_step}/{total_steps}",
            flush=True,
        )

    print(
        f"[D15 RoboLab Train:{args.budget}/{args.model}] trainable={n_params/1e6:.2f}M "
        f"eps={len(bank.kept_train_eps)} steps={start_step}->{total_steps} val_every={val_every}",
        flush=True,
    )

    t_start = time.monotonic()
    t_win = t_start
    loss_acc = 0.0
    n_acc = 0
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for step in range(start_step + 1, total_steps + 1):
        policy.train()
        batch = bank.sample_train_batch(args.batch_size, rng)
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss_droid(
                obs_4x4=batch["obs_4x4"],
                proprio_8d=batch["proprio_8d"],
                actions_8d=batch["actions_8d"],
                precomputed_demo_768=batch["precomputed_demo_768"],
                chunk_pad_mask=batch["chunk_pad_mask"],
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        opt.step()
        sched.step()
        ema.step(trainable_params)

        loss_acc += float(loss.item())
        n_acc += 1

        if step % 500 == 0 or step == 1:
            dt = max(time.monotonic() - t_win, 1e-6)
            print(
                f"[D15 RL:{args.budget}/{args.model}] step={step}/{total_steps} "
                f"loss={loss_acc/n_acc:.5f} lr={sched.get_last_lr()[0]:.2e} "
                f"({n_acc/dt:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )
            loss_acc = 0.0
            n_acc = 0
            t_win = time.monotonic()

        if step % val_every == 0 or step == orig_steps or step == total_steps:
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_validation_droid(policy, bank, batch_size=128, ddim_max_samples=512)
            is_best = val_m["cross_mse8"] < best_mse
            history.append({"step": step, "is_best": is_best, **val_m})
            print(
                f"  [VAL:{args.budget}/{args.model} @{step}] cross_mse8={val_m['cross_mse8']:.5f} "
                f"W/C={val_m['wrong_over_cross']:.3f}x ND/C={val_m['nodemo_over_cross']:.3f}x "
                f"sink={val_m['val_sink_mass']:.4f} grip={100*val_m['cross_grip_acc']:.1f}%"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_mse = val_m["cross_mse8"]
                best_step = step
                best_val = dict(val_m)
                atomic_torch_save(
                    {
                        "policy_state_dict": {k: v.cpu() for k, v in policy.state_dict().items()},
                        "action_normalizer": policy.action_normalizer.state_payload(),
                        "proprio_normalizer": policy.proprio_normalizer.state_payload(),
                        "config": config,
                        "step": step,
                        "val_metrics": best_val,
                    },
                    out_dir / "best.pt",
                )
            if step == orig_steps:
                atomic_torch_save(
                    {
                        "policy_state_dict": {k: v.cpu() for k, v in policy.state_dict().items()},
                        "action_normalizer": policy.action_normalizer.state_payload(),
                        "proprio_normalizer": policy.proprio_normalizer.state_payload(),
                        "config": config,
                        "step": step,
                        "val_metrics": val_m,
                    },
                    out_dir / f"orig_step_{orig_steps}.pt",
                )
            ema.restore(trainable_params)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_val": best_val, "history": history},
                out_dir / "metrics.json",
            )
            if step < total_steps:
                atomic_torch_save(
                    {
                        "step": step,
                        "best_mse": best_mse,
                        "best_step": best_step,
                        "best_val": best_val,
                        "history": history,
                        "rng_state": rng.bit_generator.state,
                        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        "optimizer_state_dict": opt.state_dict(),
                        "scheduler_state_dict": sched.state_dict(),
                        "ema_state_dict": ema.state_dict(),
                    },
                    resume_path,
                )

    if resume_path.is_file():
        resume_path.unlink(missing_ok=True)

    passed = (
        best_val.get("val_sink_mass", 1.0) <= GATE_DOWNSTREAM_VAL_SINK_MAX
        and best_val.get("wrong_over_cross", 0.0) >= GATE_DOWNSTREAM_WRONG_CROSS_MIN
    )
    gate = {
        "model": args.model,
        "budget": args.budget,
        "seed": int(args.seed),
        "passed": bool(passed),
        "best_step": int(best_step),
        "best_cross_mse8": best_val.get("cross_mse8"),
        "val_sink_mass": best_val.get("val_sink_mass"),
        "wrong_over_cross": best_val.get("wrong_over_cross"),
        "nodemo_over_cross": best_val.get("nodemo_over_cross"),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    atomic_write_json(gate, out_dir / "val_gate.json")
    print(f"[D15 RoboLab DONE] robolab/{args.budget}/{args.model} | {gate}", flush=True)


if __name__ == "__main__":
    main()
