"""D13 Training Budget Scaling, Domain Alternation Schedule, Exposure Tracking & Convergence Check.

Implements the exact exposure-matched budget scaling rules for LIBERO + DROID 30K:

  1. Proportional sampling (`p_libero = N_libero / (N_libero + N_droid)`):
       scale        = (N_libero + N_droid) / N_libero
       total_steps  = ceil(16000 * scale)
       stage1_steps = ceil(4000 * scale)

  2. Balanced / custom domain sampling (`p_libero`, `p_droid = 1 - p_libero`):
       scale        = max(1 / p_libero, N_droid / (N_libero * p_droid))
       total_steps  = ceil(16000 * scale)
       stage1_steps = ceil(4000 * scale)

Guarantees BOTH:
  - LIBERO training exposures >= historical D3 (16,000 * 256 = 4,096,000 clips),
  - DROID equivalent per-chunk epochs >= historical D3 LIBERO per-chunk epochs.

Synchronously scales Stage 1, Stage 2, LR warmup/decay, Anchor freeze & gradient calibration
milestones, validation cadence, and checkpoint saves (always preserving step 16,000!).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import (
    BASE_LIBERO_STAGE1_STEPS,
    BASE_LIBERO_STAGE2_STEPS,
    BASE_LIBERO_TOTAL_STEPS,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_WARMUP_PROPORTION,
)


@dataclass(frozen=True)
class ScaledBudgetPlan:
    sampling_mode: str            # "balanced" or "proportional"
    n_libero_chunks: int
    n_droid_chunks: int
    p_libero: float
    p_droid: float
    batch_size: int
    base_total_steps: int
    base_stage1_steps: int
    base_stage2_steps: int
    scale: float
    total_steps: int
    stage1_steps: int
    stage2_end: int
    warmup_steps: int
    ema_decay: float
    eval_every: int
    log_every: int
    health_check_steps_after_s1: int
    health_check_stop_step: int
    anchor_calib_steps: Tuple[int, ...]
    milestone_steps: Tuple[int, ...]
    expected_libero_steps: int
    expected_droid_steps: int
    expected_libero_exposures: int
    expected_droid_exposures: int
    base_libero_exposures: int
    base_libero_equiv_epochs: float
    expected_libero_equiv_epochs: float
    expected_droid_equiv_epochs: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["anchor_calib_steps"] = list(self.anchor_calib_steps)
        d["milestone_steps"] = list(self.milestone_steps)
        return d


def compute_scaled_budget(
    *,
    n_libero_chunks: int,
    n_droid_chunks: int,
    sampling_mode: str = "balanced",
    p_libero: Optional[float] = None,
    batch_size: int = PRETRAIN_BATCH_SIZE,
    base_total_steps: int = BASE_LIBERO_TOTAL_STEPS,
    base_stage1_steps: int = BASE_LIBERO_STAGE1_STEPS,
    base_stage2_steps: int = BASE_LIBERO_STAGE2_STEPS,
    warmup_proportion: float = PRETRAIN_WARMUP_PROPORTION,
    ema_decay: float = PRETRAIN_EMA_DECAY,
    total_steps_override: Optional[int] = None,
    stage1_steps_override: Optional[int] = None,
) -> ScaledBudgetPlan:
    """Compute exact exposure-matched multi-source training budget and scaled milestones."""
    assert n_libero_chunks > 0, f"n_libero_chunks must be > 0, got {n_libero_chunks}"
    assert n_droid_chunks > 0, f"n_droid_chunks must be > 0, got {n_droid_chunks}"
    assert sampling_mode in ("balanced", "proportional"), f"Invalid sampling_mode={sampling_mode!r}"

    if sampling_mode == "proportional":
        p_lib = float(n_libero_chunks) / float(n_libero_chunks + n_droid_chunks)
        p_dro = 1.0 - p_lib
        scale = float(n_libero_chunks + n_droid_chunks) / float(n_libero_chunks)
    else:
        p_lib = 0.50 if p_libero is None else float(p_libero)
        assert 0.05 <= p_lib <= 0.95, f"p_libero={p_lib} out of valid range [0.05, 0.95]"
        p_dro = 1.0 - p_lib
        scale = max(1.0 / p_lib, float(n_droid_chunks) / (float(n_libero_chunks) * p_dro))

    if total_steps_override is not None:
        total_steps = int(total_steps_override)
        eff_scale = float(total_steps) / float(base_total_steps)
    else:
        total_steps = int(math.ceil(base_total_steps * scale))
        eff_scale = scale

    if stage1_steps_override is not None:
        stage1_steps = int(stage1_steps_override)
    else:
        stage1_steps = int(math.ceil(base_stage1_steps * eff_scale))
    stage1_steps = min(stage1_steps, max(1, total_steps - 1))

    # Stage 2 preserves exact historical proportion: [stage1_steps, stage2_end] = 25% of total
    stage2_len = max(1, int(math.ceil((base_stage2_steps - base_stage1_steps) * eff_scale)))
    stage2_end = min(total_steps, stage1_steps + stage2_len)

    warmup_steps = max(1, int(round(warmup_proportion * total_steps)))

    # Anchor gradient calibration milestones scaled from historical D3 {4250, 5000, 8500}
    calib_raw = [
        stage1_steps + max(50, int(round(250 * eff_scale))),
        stage1_steps + max(200, int(round(1000 * eff_scale))),
        stage2_end + max(100, int(round(500 * eff_scale))),
    ]
    anchor_calib_steps = tuple(sorted({min(max(s, stage1_steps + 1), total_steps) for s in calib_raw}))

    # Evaluation & logging cadence scaled cleanly (8-16 eval checkpoints across the full run)
    if total_steps <= 20_000:
        eval_every = 2000
    elif total_steps <= 50_000:
        eval_every = 4000
    elif total_steps <= 100_000:
        eval_every = 8000
    else:
        eval_every = 10000
    log_every = max(200, min(1000, eval_every // 10))

    # Short-run health check window right after Stage 1 (covers first Anchor grad-calib + transition)
    health_after_s1 = max(1000, min(2000, int(round(1200 * min(eff_scale, 2.0)))))
    health_stop = min(total_steps, stage1_steps + health_after_s1)

    # Milestone checkpoints: ALWAYS preserve original 16,000 step (whether it falls in Stage 1
    # when scale >= 4 or Stage 2/3 when scale < 4), plus stage1_steps, stage2_end, and 25/50/75/100%
    ms_set = {total_steps, stage1_steps, stage2_end}
    if total_steps >= base_total_steps:
        ms_set.add(int(base_total_steps))
    for frac in (0.25, 0.50, 0.75):
        s_m = int(round(total_steps * frac))
        if s_m > 0:
            ms_set.add(s_m)
    milestone_steps = tuple(sorted(s for s in ms_set if 0 < s <= total_steps))

    # Expected exposures and equivalent epochs
    sched = DomainSchedule(p_libero=p_lib)
    exp_lib_steps, exp_dro_steps = sched.count_steps(1, total_steps)
    exp_lib_clips = exp_lib_steps * int(batch_size)
    exp_dro_clips = exp_dro_steps * int(batch_size)
    base_lib_clips = int(base_total_steps) * int(batch_size)

    return ScaledBudgetPlan(
        sampling_mode=sampling_mode,
        n_libero_chunks=int(n_libero_chunks),
        n_droid_chunks=int(n_droid_chunks),
        p_libero=round(p_lib, 6),
        p_droid=round(p_dro, 6),
        batch_size=int(batch_size),
        base_total_steps=int(base_total_steps),
        base_stage1_steps=int(base_stage1_steps),
        base_stage2_steps=int(base_stage2_steps),
        scale=round(eff_scale, 4),
        total_steps=total_steps,
        stage1_steps=stage1_steps,
        stage2_end=stage2_end,
        warmup_steps=warmup_steps,
        ema_decay=float(ema_decay),
        eval_every=eval_every,
        log_every=log_every,
        health_check_steps_after_s1=health_after_s1,
        health_check_stop_step=health_stop,
        anchor_calib_steps=anchor_calib_steps,
        milestone_steps=milestone_steps,
        expected_libero_steps=exp_lib_steps,
        expected_droid_steps=exp_dro_steps,
        expected_libero_exposures=exp_lib_clips,
        expected_droid_exposures=exp_dro_clips,
        base_libero_exposures=base_lib_clips,
        base_libero_equiv_epochs=round(base_lib_clips / float(n_libero_chunks), 3),
        expected_libero_equiv_epochs=round(exp_lib_clips / float(n_libero_chunks), 3),
        expected_droid_equiv_epochs=round(exp_dro_clips / float(n_droid_chunks), 3),
    )


class DomainSchedule:
    """Deterministic low-discrepancy domain alternation for full B=256 in-domain batches.

    For `p_libero = 0.50`, produces exact alternation `libero, droid, libero, droid, ...`.
    For arbitrary `p_libero in (0, 1)`, uses Bresenham/DDA rounding:
        step s (1-indexed) is `libero` iff `floor(s * p_libero) > floor((s - 1) * p_libero)`.
    Guarantees:
      - Zero stochastic drift: over any prefix `1..T`, `|count_libero(T) - T * p_libero| < 1`.
      - Pure function of `step`: crash resume & DDP ranks always agree bit-for-bit on domain(step).
    """

    def __init__(self, p_libero: float = 0.50):
        assert 0.0 < float(p_libero) < 1.0, f"p_libero must be in (0, 1), got {p_libero}"
        self.p_libero = float(p_libero)
        self.p_droid = 1.0 - self.p_libero

    def domain_for_step(self, step: int) -> str:
        assert step >= 1, f"step must be 1-indexed (>=1), got {step}"
        # For exact 0.5, make odd steps libero and even steps droid cleanly
        if abs(self.p_libero - 0.5) < 1e-9:
            return "libero" if (step % 2 == 1) else "droid"
        c_cur = int(math.floor(step * self.p_libero + 1e-12))
        c_prev = int(math.floor((step - 1) * self.p_libero + 1e-12))
        return "libero" if c_cur > c_prev else "droid"

    def count_steps(self, start_step: int, end_step: int) -> Tuple[int, int]:
        """Count `(n_libero_steps, n_droid_steps)` in inclusive range `[start_step, end_step]`."""
        if end_step < start_step:
            return 0, 0
        n_lib = sum(1 for s in range(start_step, end_step + 1) if self.domain_for_step(s) == "libero")
        n_tot = end_step - start_step + 1
        return n_lib, n_tot - n_lib


class ExposureTracker:
    """Tracks exact per-domain clip exposures, episode coverage, and equivalent chunk epochs."""

    def __init__(
        self,
        *,
        n_libero_chunks: int,
        n_droid_chunks: int,
        n_chain_chunks: int = 0,
        n_combo_chunks: int = 0,
    ):
        self.n_libero_chunks = max(int(n_libero_chunks), 1)
        self.n_droid_chunks = max(int(n_droid_chunks), 1)
        self.n_chain_chunks = max(int(n_chain_chunks), 1)
        self.n_combo_chunks = max(int(n_combo_chunks), 1)
        self.steps: Dict[str, int] = {"libero": 0, "droid": 0}
        self.clips: Dict[str, int] = {"libero": 0, "droid": 0, "chain": 0, "combination": 0}

    def record_step(
        self,
        domain: str,
        batch_size: int,
        *,
        chain_clips: int = 0,
        combo_clips: int = 0,
    ) -> None:
        self.steps[domain] = self.steps.get(domain, 0) + 1
        self.clips[domain] = self.clips.get(domain, 0) + int(batch_size)
        if domain == "libero":
            self.clips["chain"] += int(chain_clips)
            self.clips["combination"] += int(combo_clips)

    def snapshot(self) -> Dict[str, Any]:
        tot_steps = max(self.steps["libero"] + self.steps["droid"], 1)
        return {
            "steps_libero": self.steps["libero"],
            "steps_droid": self.steps["droid"],
            "actual_p_libero": round(self.steps["libero"] / tot_steps, 4),
            "actual_p_droid": round(self.steps["droid"] / tot_steps, 4),
            "clips_libero": self.clips["libero"],
            "clips_chain": self.clips["chain"],
            "clips_combination": self.clips["combination"],
            "clips_droid": self.clips["droid"],
            "equiv_epochs_libero": round(self.clips["libero"] / self.n_libero_chunks, 3),
            "equiv_epochs_chain": round(self.clips["chain"] / self.n_chain_chunks, 3),
            "equiv_epochs_combination": round(self.clips["combination"] / self.n_combo_chunks, 3),
            "equiv_epochs_droid": round(self.clips["droid"] / self.n_droid_chunks, 3),
            "libero_vs_d3_16k_ratio": round(
                self.clips["libero"] / float(BASE_LIBERO_TOTAL_STEPS * PRETRAIN_BATCH_SIZE), 3
            ),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {"steps": dict(self.steps), "clips": dict(self.clips)}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        for k, v in sd.get("steps", {}).items():
            self.steps[k] = int(v)
        for k, v in sd.get("clips", {}).items():
            self.clips[k] = int(v)


def assess_convergence_trend(
    history: Sequence[Dict[str, Any]],
    *,
    metric_key: str = "mean_reuse_soft_r2",
    min_points: int = 4,
    gain_threshold: float = 0.008,
    extend_fraction: float = 0.25,
) -> Dict[str, Any]:
    """Check whether tail validation curve has plateaued or still shows material improvement.

    Used at the end of scaled pretraining to decide whether both D13-LAM and D13-Reuse should
    receive a matched compute extension (always applied identically to both models for fairness).
    """
    pts: List[Tuple[int, float]] = []
    for rec in history:
        st = int(rec.get("step", 0))
        val = rec.get("val", {})
        if metric_key in val and val[metric_key] is not None:
            pts.append((st, float(val[metric_key])))
        elif metric_key == "lam_val_loss" and "lam_val" in val:
            lv = val["lam_val"].get("mean_lam_loss")
            if lv is not None:
                pts.append((st, -float(lv)))  # negate so higher = better

    if len(pts) < min_points:
        return {
            "converged": True,
            "reason": f"insufficient_points({len(pts)}<{min_points})",
            "tail_delta": 0.0,
            "recommended_extra_steps": 0,
        }

    pts.sort(key=lambda x: x[0])
    last_step, last_val = pts[-1]
    prev_idx = max(0, len(pts) - max(2, len(pts) // 4) - 1)
    prev_step, prev_val = pts[prev_idx]
    delta = last_val - prev_val
    still_improving = delta > float(gain_threshold)
    extra = int(math.ceil(last_step * extend_fraction)) if still_improving else 0
    return {
        "converged": not still_improving,
        "metric_key": metric_key,
        "prev_step": prev_step,
        "prev_val": round(prev_val, 5),
        "last_step": last_step,
        "last_val": round(last_val, 5),
        "tail_delta": round(delta, 5),
        "gain_threshold": float(gain_threshold),
        "recommended_extra_steps": extra,
    }
