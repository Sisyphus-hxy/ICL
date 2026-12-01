"""Compact live progress & score dashboard for E21 runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from . import E21_OUTPUT_DIR


def _load_json(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main() -> None:
    pol_root = E21_OUTPUT_DIR / "policies"
    eval_root = E21_OUTPUT_DIR / "eval"
    rows: List[str] = []

    if not pol_root.is_dir():
        print("No E21 policies yet.")
        return

    for arch_dir in sorted(pol_root.iterdir()):
        if not arch_dir.is_dir():
            continue
        for enc_dir in sorted(arch_dir.iterdir()):
            if not enc_dir.is_dir():
                continue
            for seed_dir in sorted(enc_dir.iterdir()):
                if not seed_dir.is_dir():
                    continue
                arch_key = arch_dir.name
                enc_key = enc_dir.name
                seed_name = seed_dir.name
                m = _load_json(seed_dir / "metrics.json")
                if m:
                    ep = len(m.get("history", []))
                    best_mse = m.get("best_val_cross_ddim_mse10", float("nan"))
                    done = (seed_dir / "last_ema.pt").is_file()
                    tr_s = f"ep{ep}{'*' if done else ''}:{best_mse:.5f}"
                else:
                    tr_s = "starting"

                ed = eval_root / arch_key / enc_key / seed_name
                protos = {}
                for pr in ("default", "shifted", "oracle_gt", "counterfactual", "no_demo"):
                    s = _load_json(ed / pr / "test_summary.json")
                    if s:
                        protos[pr] = s

                def _fmt(pr: str, field: str = "demo_following_rate") -> str:
                    if pr not in protos:
                        return "  --- "
                    return f"{100.0 * protos[pr][field]:5.1f}%"

                m3 = "  --- "
                if all(k in protos for k in ("default", "shifted", "oracle_gt")):
                    v = (
                        protos["default"]["demo_following_rate"]
                        + protos["shifted"]["demo_following_rate"]
                        + protos["oracle_gt"]["demo_following_rate"]
                    ) / 3.0
                    m3 = f"{100.0 * v:5.2f}%"

                rows.append(
                    f"{arch_key:<21} {enc_key:<16} {seed_name:<7} {tr_s:<16} | "
                    f"Def={_fmt('default')} Shf={_fmt('shifted')} OGT={_fmt('oracle_gt')} "
                    f"M3={m3} | CF={_fmt('counterfactual')} WOrig={_fmt('counterfactual', 'orig_task_rate')} "
                    f"ND={_fmt('no_demo')}"
                )

    print(f"E21 Runs ({len(rows)}):")
    for r in rows:
        print(" ", r)


if __name__ == "__main__":
    main()
