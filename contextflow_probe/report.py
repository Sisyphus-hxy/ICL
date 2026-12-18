"""Aggregate probe outputs into REPORT.md at the experiment root."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _md(df: pd.DataFrame) -> str:
    """Minimal GitHub-markdown table (avoids the optional `tabulate` dep)."""
    cols = list(df.columns)
    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="contextflow_probe/outputs/demo_repr")
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    if not root.is_absolute():
        root = ICL_ROOT / root

    idx = pd.read_csv(root / "latents" / "index.csv", dtype={"seed": "string"})
    selfcheck = json.loads((root / "latents" / "encode_selfcheck.json").read_text())
    rel = pd.read_csv(root / "repr" / "cosine_by_relation.csv")
    probe = pd.read_csv(root / "repr" / "linear_probe.csv")
    retr = pd.read_csv(root / "repr" / "retrieval_by_group.csv")
    sens = pd.read_csv(root / "repr" / "layout_sensitivity.csv")
    summ = pd.read_csv(root / "decode" / "summary.csv")
    repr_sum = json.loads((root / "repr" / "repr_summary.json").read_text())

    # Paired per-query comparisons between matched decoders (same test queries).
    from scipy import stats as _st

    conds = ["self", "same_task_diff_layout", "diff_task_same_layout", "diff_task_diff_layout", "no_demo"]
    ev = {c: np.load(root / "decode" / c / "eval.npz", allow_pickle=True) for c in conds}
    paired_rows = []
    for a, b in [("self", "no_demo"), ("same_task_diff_layout", "no_demo"),
                 ("diff_task_same_layout", "no_demo"), ("diff_task_diff_layout", "no_demo"),
                 ("self", "same_task_diff_layout"), ("same_task_diff_layout", "diff_task_same_layout")]:
        d = ev[a][a] - ev[b][b]
        t, pt = _st.ttest_rel(ev[a][a], ev[b][b])
        _, pw = _st.wilcoxon(d)
        paired_rows.append({"a_minus_b": f"{a} - {b}", "dMSE": float(d.mean()),
                            "paired_t": float(t), "p_ttest": float(pt),
                            "p_wilcoxon": float(pw), "frac_a_better": float((d < 0).mean())})
    paired = pd.DataFrame(paired_rows)

    L = []
    w = L.append
    w("# ContextFlow Demo-Encoder representation probe\n")
    w("Frozen `ContextFlow_run1/19999` encoder; z_D = 128 tokens x 2048 "
      "(img_base 32 | img_wrist 32 | state 32 | action 32), float32.\n")
    w("Data: `bpp/datasets/libero/libero_spatial_selected_combinations_view` "
      f"— {idx.task.nunique()} tasks, {len(idx)} episodes. Layout id = episode seed; "
      "split: seed%10 in {7,8,9} -> test (global, so same seed is always same split).\n")
    w(f"Encoder self-check vs `embed_midfix` slices: max|d|={selfcheck['max_abs_diff']:.2e} "
      f"(midfix_len={selfcheck['midfix_len']}).\n")

    w("\n## 1. Representation probe\n")
    w("### Pairwise cosine by relation\n")
    w(_md(rel[rel.group == "all"][["relation", "n_pairs", "cos_mean", "cos_std"]]))
    w("\n\nPer token-group (cos_mean):\n")
    piv = rel[rel.group != "all"].pivot(index="group", columns="relation", values="cos_mean")
    w(_md(piv.reset_index()))
    w("\n\n### Leave-one-out task retrieval\n")
    ap_ = repr_sum["retrieval"]["all_pooled"]
    w(f"pooled z_D: top1={ap_['top1']:.3f}, top5={ap_['top5']:.3f} "
      f"(chance top1 ~= {ap_['chance_top1']:.3f}). Per token-group:\n")
    w(_md(retr))
    w("\n\n### Linear probe (ridge, train layouts -> held-out layouts)\n")
    w(_md(probe))
    w("\n\n### Layout sensitivity (within-task Spearman r: |z_i-z_j| vs |layout_i-layout_j|)\n")
    ws = sens[sens.group == "all"]
    w(f"mean r = {ws.spearman_r.mean():.3f} over {len(ws)} tasks\n")
    w(_md(ws))

    w("\n\n## 2. Action decoding probe (G(o_t, z_D) -> 50x7 chunk)\n")
    main_eval = summ[summ.decoder == summ.eval_input]
    w(_md(main_eval[["decoder", "mse_mean", "mse_ci95", "mae_raw_mean", "n"]]))
    w("\n\nAblations (trained decoder -> modified eval input):\n")
    abl = summ[summ.decoder != summ.eval_input]
    w(_md(abl[["decoder", "eval_input", "mse_mean", "mse_ci95"]]))

    w("\n\n### Paired per-query tests (same 1144 test queries, matched decoders)\n")
    w(_md(paired))
    w("\n\n`__shuffled__` permutes the 128 z_D tokens; it is a no-op for this "
      "decoder because the cross-attention KV set has no positional encoding "
      "(permutation-invariant by construction) — identical numbers are expected, "
      "not evidence of decoder robustness.\n")
    w("`no_demo` eval-input on demo-trained decoders (and vice versa) is an "
      "out-of-distribution input; the blow-ups (1.6–7.2) reflect OOD, not a "
      "meaningful conditioning comparison. The clean comparisons are the "
      "matched-train/eval diagonal above plus the paired tests.\n")

    w("\n\n## Findings\n")
    w("1. **z_D is highly task/episode-specific and weakly layout-sensitive.** "
      "Same-task latents across different layouts have cosine 0.9996; task is "
      "decodable at 100% on held-out layouts; within-task Spearman r between "
      "|dz| and layout distance is ~0.12 (weak). The representation is dominated "
      "by task+episode identity.\n")
    w("2. **The latent is exploitable by a lightweight decoder, mostly as "
      "episode-specific content.** Self-conditioning cuts test MSE from 0.078 "
      "(state-only) to 0.050 (-36%, paired p=3e-23): the decoder can read "
      "action-relevant detail out of z_D.\n")
    w("3. **Cross-layout same-task transfer is nearly absent.** "
      "same_task_diff_layout gives 0.074 vs 0.078 no-demo (paired t p=0.13, "
      "n.s.; Wilcoxon p=4.5e-5 but effect size ~6% of the self-demo gain). A "
      "same-task demo in a different layout is only marginally better than no "
      "demo at all.\n")
    w("4. **Wrong-task demos actively hurt** (+0.037 MSE vs no-demo, "
      "p~1e-28), and feeding the *same* wrong-task inputs to the self-decoder "
      "costs 6-7x error (0.32-0.37). The decoder does parse task/behavior "
      "content from z_D — it gets misled, it is not ignoring the demo.\n")
    w("5. **Attribution.** The bottleneck is not decoder exploitation (the same "
      "decoder exploits self-demos well and is sensitive to demo content) nor a "
      "cross-layout representational mismatch (latents barely change across "
      "layouts). Rather, the transferable *action-centric* component — the "
      "layout-invariant 'how' — is small relative to the episode-specific "
      "content: z_D mostly encodes *what* task and *which* trajectory, and the "
      "part that helps decoding is largely bound to the demo's own layout/"
      "trajectory.\n")
    w("\n\n### Caveats\n")
    w("- 'process' has no explicit label; operationalized as pick-source group "
      "(cookie_box vs plate vs stove etc.) in the pick_process probe.\n")
    w("- One 50-ep unseeded layout exists in 1 task; unseeded eps fall back "
      "deterministically in splits and are excluded from same-layout pairing.\n")
    w("- Single seed / single run per decoder; CIs are over queries, not seeds.\n")
    w("- Decoder is a 6.9M-param Perceiver; stronger decoders might extract "
      "slightly more cross-layout signal, but the wrong-task-harm result bounds "
      "how much transferable content can be there.\n")

    (root / "REPORT.md").write_text("\n".join(L))
    print(f"[report] wrote {root/'REPORT.md'}")


if __name__ == "__main__":
    main()
