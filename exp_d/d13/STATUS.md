# D13 Status — Universal Behavior Encoder: LIBERO + DROID 30K

**Current State**: **Pretraining, All Pre-Policy Diagnostics, `d13_reuse/combo` Eval & `d13_reuse/chain` Policy DONE — GPU 4 Stopped for Offload to `10.132.26.166`**

## Stage Checklist

| Stage | Status | Notes |
|---|---|---|
| 1. Historical Negative-Transfer Audit (`E34–E41`, `D2–D12`) | **DONE** | Codified in `audit_data.py` (5 root causes: budget dilution, 83/17 batch imbalance, 15fps vs 20fps scale mismatch, single-domain Anchor E0, same-trajectory multi-view leakage). |
| 2. D13 Full Codebase (`exp_d/d13/`) | **DONE** | `__init__.py`, `budget.py`, `data.py`, `audit_data.py`, `model.py`, `pretrain.py`, `eval_diagnostics.py`, `train_policy.py`, `eval_cl.py`, `analyze_and_report.py`, `scripts/*.sh`, `tests/test_d13_core.py`. |
| 3. Core Unit & Synthetic Integration Tests | **DONE** | `test_d13_core.py` 7/7 passed + live GPU 6 `slab_device=cuda` rotation pass (`42,573,312` exact params, budget formulas & 16K milestone, `per_camera_shards` 30K stratified curation & bit-exact parity, temporal & same-trajectory multi-view isolation across `ram`/`mmap`/`slab`, per-domain `y_rms`, `bg_floor=0.05` export parity, Stage-1→variant handoff, paired Interaction stats & 6/6 historical `seed=42` baselines verified). |
| 4. DROID 30K Cache & Environment Readiness | **DONE** | Full DROID 1.0.1 cache (`48/48` shards, `verification_report.json` `PASS`, `patch_max_abs=0.0`) verified; stratified DROID 30K Train (`30,000` phys eps / `658,139` 0.8s chunks) + `1,500` Val + `1,500` Test audited (`isolation_pass=true`, `train_ids_sha256=1588bc2220ec70ed`). |
| 5. Multi-Source Stage 1 & Health Check | **DONE** | Stage 1 (`0 -> 19,819`, `6.7 it/s`, `E0=6b22c7bad65ec171`, `y_rms L=0.5707 / D=0.6823`) & both short-run health checks (`19,819 -> 21,819`) **PASSED** (`D13-Reuse` 23/23: `ReuR2 L=0.179 / D=0.068`, `GainNull L=+0.1365 / D=+0.0335`, `same_ep=0`; `D13-LAM` 11/11: `eRank=79.51`, `grad_D/L=0.72`). |
| 6. Scaled Pretraining (`D13-LAM` & `D13-Reuse`) | **DONE** | Both models completed full `79,273`-step scaled budget (`50/50` balanced, 100% unique coverage of all 30K DROID & 20K LIBERO eps, `chunk_cache_32x768.pt` exported): `D13-Reuse` (`3h47m`, `4.72 it/s`, `z_op eRank=162.71`, `ReuR2 L=0.466 / D=0.167`, `GainNull L=+0.2354 / D=+0.0919`, `lam_val=2.162`); `D13-LAM` (`2h50m`, `6.83 it/s`, `z_op eRank=70.95`, `lam_val=2.039`). |
| 7. Frozen Diagnostics (LIBERO + DROID) & Downstream `N=1,000` Eval | **IN PROGRESS (Handed Off to `10.132.26.166`)** | Pre-policy diagnostics (`multi_domain`, `libero_repr`, `d61`, `d63`), `d13_reuse/combination` (`def=41.20% / shf=38.60% / N=1000=39.90% / CF=0.50% / NoDemo=0.00%`), and `d13_reuse/chain` policy (`PASS`, `best val mse=0.01895 @29,491`, `wrong_r=1.501x`) DONE. GPU 4 stopped cleanly; remaining (`d13_reuse/chain` eval, `d13_lam` combo+chain, `phase0e/0f`, report) handed off to `10.132.26.166`. |
| 8. Final `REPORT.md`, Figures & Scaling/Interaction Analysis | **PENDING** | Generated automatically by `analyze_and_report.py`. |
