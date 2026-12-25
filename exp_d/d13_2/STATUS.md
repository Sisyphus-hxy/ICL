# D13.2 Status — Unified Multi-Dataset Behavior Encoder with Cross-Domain Reuse

**Last Updated**: 2026-12-25 02:35 CST (Server `165`, Physical GPUs `2`, `3`, `5` — RTX 6000D × 3)
**Current State**: **100% COMPLETE (Phase 0–5)**. All 5/5 D13.2 arms (`d13_2_lam`, `d13_2_a`, `d13_2_b`, `d13_2_c`, `d13_2_d`) and all 5/5 historical RoboLab baselines re-evaluated on Isaac Sim `6.0.1.0` (`eval_hist_isaac6/`) are verified complete (`0` missing/corrupt files). Final statistical analysis, 8 CSV tables, 5 figures, `d13_2_summary.json`, and `REPORT.md` are generated.

## Ten-Model Unified Closed-Loop Summary (`seed=42`)

| Model | LIBERO Combo (`N=1000`, Def/Shf) | LIBERO Chain (`N=1000`, Def/Shf) | RoboLab Sim (`N=480`, Isaac 6.0.1, Def/Shf) | RoboLab Real→Sim (`N=160`, Isaac 6.0.1) |
|---|---:|---:|---:|---:|
| `raw_125hz` (Pure DINO) | 36.30% (35.4/37.2) | 40.60% (40.6/40.6) | 41.67% (65.4/17.9) | 6.88% |
| `lam_base` (LIBERO-only) | 38.10% (36.6/39.6) | 50.20% (51.0/49.4) | 36.04% (51.2/20.8) | 12.50% |
| `d3_cell_reuse` (LIBERO-only) | **44.60%** (48.2/41.0) | **52.70%** (53.4/52.0) | 42.71% (67.1/18.3) | 11.25% |
| `d13_lam` (Orig D13) | 33.20% (33.8/32.6) | 43.50% (42.4/44.6) | 38.12% (58.3/17.9) | 10.62% |
| `d13_reuse` (Orig D13) | 39.90% (41.2/38.6) | 46.50% (48.0/45.0) | 36.25% (51.7/20.8) | **13.12%** |
| `d13_2_lam` (Mixed LAM) | 36.80% (34.2/39.4) | 36.20% (35.6/36.8) | 33.96% (50.4/17.5) | 9.38% |
| `d13_2_a` (`same + E0`) | **44.00%** (43.0/45.0) | 44.50% (47.4/41.6) | **47.50%** (70.8/24.2) | 8.12% |
| `d13_2_b` (`global + E0`) | 40.60% (40.2/41.0) | 46.60% (49.4/43.8) | 43.33% (67.1/19.6) | 6.88% |
| `d13_2_c` (`same + DINO`) | 40.50% (41.6/39.4) | 41.00% (42.4/39.6) | 41.88% (64.2/19.6) | 9.38% |
| `d13_2_d` (`global + DINO`) | 41.50% (41.4/41.6) | **50.00%** (53.2/46.8) | 40.62% (61.7/19.6) | 11.25% |

## Stage Checklist

| Phase / Stage | Status | Details |
|---|---|---|
| Phase 0–2: Pretraining (Shared 4K Stage 1 + 5 Arms 32K) | **DONE (5/5)** | Verified shared 4K Anchor `E0`, exact 1:1 exposure (`4.096M` each, `100%` ep coverage), zero leakage. |
| Phase 3: Diagnostics (4 Stages) | **DONE (4/4)** | Cross-domain reuse (4-dir/eq-pool/interventions), physical GT coverage, D6.1/D6.3/cell probes, RoboLab & xdom retrieval. |
| Phase 4.1: LIBERO Closed-Loop (`10/10` runs, `10,000` trials) | **DONE (10/10)** | Complete across 5 D13.2 arms × `{combination, chain}` (Default 500 + Shifted 500, no CF/NoDemo). |
| Phase 4.2a: RoboLab D13.2 (`Isaac Sim 6.0.1.0`, `3,200` trials) | **DONE (5/5)** | Complete across 5 D13.2 arms × `{default 240, shifted 240, real_demo 160}` (PathTracing `spp=2 + OptiX`). |
| Phase 4.2b: RoboLab Historical Re-Eval (`eval_hist_isaac6/`, `3,200` trials) | **DONE (5/5)** | All 5 historical baselines re-evaluated on Isaac Sim `6.0.1.0` reusing frozen policies; unmixed from Isaac Sim `5.0.0.0`. |
| Phase 5: Statistical Analysis, Figures & Final `REPORT.md` | **DONE** | `REPORT.md`, `outputs/d13_2_summary.json`, `outputs/tables/table1..table8.csv`, `outputs/figures/fig1..fig5.png`. |
