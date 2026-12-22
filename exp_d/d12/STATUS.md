# D12 Experiment Status Log

Updated: 2026-12-21 13:20 CST — **ALL APPLICABLE EXPERIMENTS COMPLETE & VERIFIED**
GPUs Used: Physical 0 (RTX A6000, 49G), 2 (RTX 6000D, 85G), 5 (RTX 6000D, 85G) (GPU 6 stopped & released at 09:07 CST per user request).
Cleanup Verified: Zero active D12 tmux sessions, zero stray sockets, GPU 0/5 memory returned to idle baseline (`15–16 MiB`).

## Final Phase Checklist
- **Phase 0 (Implementation & Mechanism Audit)**: **DONE** — [phase0_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase0/phase0_audit.json), [phase0_dual_stream_summary.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase0/phase0_dual_stream_summary.csv)
- **Phase 1 (Fixed-Cache Multi-Seed Verification — 12 Core + 4 Pure DINO + 18 Phase 0F)**: **DONE (24/24 complete)**
  - Combination (`H=12`, 3 seeds): `Pure DINO 42.10±5.10%`, `D3 40.90±5.32%`, `D11-A 40.10±5.99%`, `LAM_Base 37.63±7.41%`.
  - Goal Chain (`H=12`, 3 seeds): **`D3 51.20±2.60%`** (`+6.77 pp` vs LAM 3/3, `+7.63 pp` vs Pure DINO 3/3), `D11-A 49.87±3.11%` (`+5.43 pp` vs LAM 3/3), `LAM_Base 44.43±6.13%`, `Pure DINO 43.57±4.88%`.
- **Phase 2 (Zero-Retrain Receding Horizon `H_exec={12,6,4,2}` + Multi-Seed `H=4`)**: **DONE**
  - `16/16` Combination `replay120` + `20/20` official `N=1,000` `H=4` runs (full 3-seed `H=4` for `LAM`, `D3`, `D11-A` on BOTH Combination and Goal Chain + `seed=42` Pure DINO).
  - Key finding: `H=4` improves Combination BiB across 8/9 runs (`D3 +6.67 pp`, `D11-A +7.89 pp`), yields seed-sensitive overall Combo SR (`D11-A +1.73±5.91 pp`, `D3 -0.27±4.08 pp`, `LAM -0.10±5.15 pp`), and degrades Goal Chain on 9/9 runs (`-4.93` to `-11.43 pp`).
- **Phase 3 (Privileged Correspondence Teacher Diagnostics)**: **DONE** — [phase3_teacher_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase3/phase3_teacher_diag.json) (triggered Phase 4).
- **Phase 4 (Conditional Correspondence Distillation `own_lam0.0015`)**: **DONE (STOPPED AFTER `seed=42` NEGATIVE RESULT)**
  - `6/6` trainings + `6/6` `0E/0F` diagnostics + `6/6` official `N=1,000 + CF + NoDemo` closed-loop evaluations complete.
  - All 6 boosted offline `B_C23_sym` Top-1 (`+22–31 pp`) and `StgLift` (`1.2 → 1.9–2.1`), yet 6/6 failed to improve closed-loop (`-0.4` to `-12.9 pp`, 4/6 significant drops). Stopped cleanly without `s43/s44` expansion.
- **Final Aggregation, Verification & Report**: **DONE**
  - [d12_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/d12_summary.json), 9 CSV tables in `outputs/tables/`, 6 figures in `outputs/figures/`, and final [REPORT.md](file:///data2/huangxiangyun/project/icl/exp_d/d12/REPORT.md).
