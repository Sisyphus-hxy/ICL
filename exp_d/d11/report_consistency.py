#!/usr/bin/env python3
"""Automatic Report & Table Consistency Assertions for D10.1 and D11.

Verifies exact arithmetic consistency between:
  1. Per-task success counts and All / BiB / Non-BiB aggregate success counts.
  2. Per-task paired transition counts (`S->wp`, `wp->S`, `n10`, `n01`) and aggregate transitions.
  3. Markdown report tables vs underlying structured JSON and CSV artifacts.

Usage:
    python -m exp_d.d11.report_consistency --check-d101
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _parse_pct(s: str) -> float:
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", s)
    if not m:
        raise ValueError(f"Cannot parse percentage from {s!r}")
    return float(m.group(1))


def _parse_pair_slash(s: str) -> Tuple[int, int]:
    m = re.search(r"(\d+)\s*/\s*(\d+)", s)
    if not m:
        raise ValueError(f"Cannot parse 'a / b' from {s!r}")
    return int(m.group(1)), int(m.group(2))


def assert_combo_json_and_csv_consistent(
    audit_json_path: Path,
    combo_csv_path: Path,
) -> Dict[str, Any]:
    """Assert exact per-task vs aggregate consistency on D10.1 Phase 0A JSON & CSV."""
    p0a = json.loads(audit_json_path.read_text())
    c1 = p0a["phase0a1_combination"]
    t_all_a = c1["transitions_1000"]["d3_to_d10a"]["all_1000"]
    t_bib_a = c1["transitions_1000"]["d3_to_d10a"]["bib_300"]
    t_non_a = c1["transitions_1000"]["d3_to_d10a"]["non_bib_700"]
    t_all_b = c1["transitions_1000"]["d3_to_d10b"]["all_1000"]
    t_bib_b = c1["transitions_1000"]["d3_to_d10b"]["bib_300"]
    t_non_b = c1["transitions_1000"]["d3_to_d10b"]["non_bib_700"]

    per_task = c1["per_task_all10"]
    assert len(per_task) == 10, f"Expected 10 Combination tasks, got {len(per_task)}"

    # Exact integer sums across tasks
    sums = {
        "all": {"n": 0, "d3": 0, "d10a": 0, "d10b": 0, "s_wp": 0, "wp_s": 0},
        "bib": {"n": 0, "d3": 0, "d10a": 0, "d10b": 0, "s_wp": 0, "wp_s": 0},
        "non_bib": {"n": 0, "d3": 0, "d10a": 0, "d10b": 0, "s_wp": 0, "wp_s": 0},
    }
    for task, v in per_task.items():
        n = int(v["n"])
        d3_c = int(round(v["d3_sr_pct"] * n / 100.0))
        da_c = int(round(v["d10a_sr_pct"] * n / 100.0))
        db_c = int(round(v["d10b_sr_pct"] * n / 100.0))
        m4 = v["d3_to_d10a_4x4"]
        # Verify 4x4 matrix marginals match d3_c and da_c
        row_s = sum(m4["Success"].values())
        col_s = sum(m4[r]["Success"] for r in m4)
        tot_4x4 = sum(sum(r.values()) for r in m4.values())
        assert tot_4x4 == n, f"{task}: 4x4 sum {tot_4x4} != n={n}"
        assert row_s == d3_c, f"{task}: 4x4 D3 Success marginal {row_s} != {d3_c}"
        assert col_s == da_c, f"{task}: 4x4 D10-A Success marginal {col_s} != {da_c}"
        # Verify paired diff n10 - n01 == da_c - d3_c
        diff_info = v["d10a_vs_d3"]
        assert diff_info["n10"] - diff_info["n01"] == da_c - d3_c, (
            f"{task}: n10({diff_info['n10']}) - n01({diff_info['n01']}) != {da_c - d3_c}"
        )

        s_wp = int(m4["Success"]["wrong_place"])
        wp_s = int(m4["wrong_place"]["Success"])
        grp = "bib" if v["is_bib"] else "non_bib"
        for k in ("all", grp):
            sums[k]["n"] += n
            sums[k]["d3"] += d3_c
            sums[k]["d10a"] += da_c
            sums[k]["d10b"] += db_c
            sums[k]["s_wp"] += s_wp
            sums[k]["wp_s"] += wp_s

    for grp, ta, tb in (
        ("all", t_all_a, t_all_b),
        ("bib", t_bib_a, t_bib_b),
        ("non_bib", t_non_a, t_non_b),
    ):
        assert sums[grp]["n"] == ta["n"], f"{grp}: n mismatch"
        assert sums[grp]["d3"] == ta["marginal_A"]["Success"], f"{grp}: D3 succ mismatch"
        assert sums[grp]["d10a"] == ta["marginal_B"]["Success"], f"{grp}: D10-A succ mismatch"
        assert sums[grp]["d10b"] == tb["marginal_B"]["Success"], f"{grp}: D10-B succ mismatch"
        assert sums[grp]["s_wp"] == ta["matrix_row_A_col_B"]["Success"]["wrong_place"], f"{grp}: S->wp mismatch"
        assert sums[grp]["wp_s"] == ta["matrix_row_A_col_B"]["wrong_place"]["Success"], f"{grp}: wp->S mismatch"

    # Cross-check CSV rows against JSON
    with open(combo_csv_path, "r", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    task_rows = [r for r in csv_rows if r["scope"].startswith("task:")]
    assert len(task_rows) == 10, f"Expected 10 task rows in CSV, got {len(task_rows)}"
    csv_d3 = sum(int(round(float(r["d3_sr_pct"]) * int(r["n"]) / 100.0)) for r in task_rows)
    csv_da = sum(int(round(float(r["d10a_sr_pct"]) * int(r["n"]) / 100.0)) for r in task_rows)
    csv_db = sum(int(round(float(r["d10b_sr_pct"]) * int(r["n"]) / 100.0)) for r in task_rows)
    csv_swp = sum(int(r["d3_to_d10a_S_to_wp"]) for r in task_rows)
    csv_wps = sum(int(r["d3_to_d10a_wp_to_S"]) for r in task_rows)
    assert csv_d3 == sums["all"]["d3"] == 446, f"CSV D3 sum {csv_d3} != 446"
    assert csv_da == sums["all"]["d10a"] == 398, f"CSV D10-A sum {csv_da} != 398"
    assert csv_db == sums["all"]["d10b"] == 367, f"CSV D10-B sum {csv_db} != 367"
    assert csv_swp == sums["all"]["s_wp"] == 157, f"CSV S->wp sum {csv_swp} != 157"
    assert csv_wps == sums["all"]["wp_s"] == 90, f"CSV wp->S sum {csv_wps} != 90"
    return sums


def assert_d101_report_markdown_consistent(
    report_path: Path,
    audit_json_path: Path,
    combo_csv_path: Path,
) -> Dict[str, Any]:
    """Parse Section 0A.1 Markdown table in D10.1 REPORT.md and assert exact match with JSON/CSV."""
    sums = assert_combo_json_and_csv_consistent(audit_json_path, combo_csv_path)
    text = report_path.read_text()

    # Locate the Section 0A.1 slice/task table
    header_marker = "| 切片 / 任务 | n | D3 SR | D10-A SR |"
    idx = text.find(header_marker)
    assert idx >= 0, f"Could not find Combination per-task table in {report_path}"
    lines = text[idx:].splitlines()
    table_lines: List[str] = []
    for ln in lines:
        if ln.strip().startswith("|"):
            table_lines.append(ln.strip())
        elif table_lines:
            break
    # Skip header + alignment row
    data_lines = table_lines[2:]
    assert len(data_lines) == 15, f"Expected 5 slice rows + 10 task rows = 15, got {len(data_lines)}"

    slice_map: Dict[str, Dict[str, Any]] = {}
    task_rows: List[Dict[str, Any]] = []
    for ln in data_lines:
        cols = [c.strip() for c in ln.strip("|").split("|")]
        assert len(cols) == 8, f"Unexpected column count ({len(cols)}) in row: {ln}"
        name = cols[0]
        n = int(cols[1])
        d3_pct = _parse_pct(cols[2])
        da_pct = _parse_pct(cols[3])
        diff_pp = float(re.search(r"([+-]?\d+(?:\.\d+)?)", cols[4]).group(1))
        db_pct = _parse_pct(cols[6])
        s_wp, wp_s = _parse_pair_slash(cols[7])
        entry = {
            "name": name,
            "n": n,
            "d3_pct": d3_pct,
            "da_pct": da_pct,
            "diff_pp": diff_pp,
            "db_pct": db_pct,
            "s_wp": s_wp,
            "wp_s": wp_s,
            "is_bib": ("BiB:" in name),
        }
        assert abs((da_pct - d3_pct) - diff_pp) <= 0.11, (
            f"Row diff mismatch in {name}: {da_pct} - {d3_pct} != {diff_pp}"
        )
        if n in (1000, 300, 700, 500):
            slice_map[name.replace("*", "").strip()] = entry
        else:
            assert n == 100, f"Expected task row n=100, got {n} in {name}"
            task_rows.append(entry)

    assert len(task_rows) == 10, f"Expected 10 task rows in REPORT.md, got {len(task_rows)}"

    # Exact integer sum checks across All, BiB, Non-BiB
    md_all = {
        "d3": sum(int(round(r["d3_pct"])) for r in task_rows),
        "d10a": sum(int(round(r["da_pct"])) for r in task_rows),
        "d10b": sum(int(round(r["db_pct"])) for r in task_rows),
        "s_wp": sum(r["s_wp"] for r in task_rows),
        "wp_s": sum(r["wp_s"] for r in task_rows),
    }
    md_bib = {
        "d3": sum(int(round(r["d3_pct"])) for r in task_rows if r["is_bib"]),
        "d10a": sum(int(round(r["da_pct"])) for r in task_rows if r["is_bib"]),
        "d10b": sum(int(round(r["db_pct"])) for r in task_rows if r["is_bib"]),
        "s_wp": sum(r["s_wp"] for r in task_rows if r["is_bib"]),
        "wp_s": sum(r["wp_s"] for r in task_rows if r["is_bib"]),
    }
    md_non = {
        "d3": sum(int(round(r["d3_pct"])) for r in task_rows if not r["is_bib"]),
        "d10a": sum(int(round(r["da_pct"])) for r in task_rows if not r["is_bib"]),
        "d10b": sum(int(round(r["db_pct"])) for r in task_rows if not r["is_bib"]),
        "s_wp": sum(r["s_wp"] for r in task_rows if not r["is_bib"]),
        "wp_s": sum(r["wp_s"] for r in task_rows if not r["is_bib"]),
    }

    for k in ("d3", "d10a", "d10b", "s_wp", "wp_s"):
        assert md_all[k] == sums["all"][k], f"REPORT.md All {k}: {md_all[k]} != {sums['all'][k]}"
        assert md_bib[k] == sums["bib"][k], f"REPORT.md BiB {k}: {md_bib[k]} != {sums['bib'][k]}"
        assert md_non[k] == sums["non_bib"][k], f"REPORT.md Non-BiB {k}: {md_non[k]} != {sums['non_bib'][k]}"

    # Verify slice rows in Markdown match task sums
    all_row = slice_map["All"]
    assert abs(all_row["d3_pct"] - md_all["d3"] / 10.0) <= 0.05
    assert abs(all_row["da_pct"] - md_all["d10a"] / 10.0) <= 0.05
    assert abs(all_row["db_pct"] - md_all["d10b"] / 10.0) <= 0.05
    assert (all_row["s_wp"], all_row["wp_s"]) == (md_all["s_wp"], md_all["wp_s"])

    bib_row = slice_map["BiB"]
    assert abs(bib_row["d3_pct"] - md_bib["d3"] / 3.0) <= 0.1
    assert abs(bib_row["da_pct"] - md_bib["d10a"] / 3.0) <= 0.1
    assert abs(bib_row["db_pct"] - md_bib["d10b"] / 3.0) <= 0.1
    assert (bib_row["s_wp"], bib_row["wp_s"]) == (md_bib["s_wp"], md_bib["wp_s"])

    non_row = slice_map["Non-BiB"]
    assert abs(non_row["d3_pct"] - md_non["d3"] / 7.0) <= 0.1
    assert abs(non_row["da_pct"] - md_non["d10a"] / 7.0) <= 0.1
    assert abs(non_row["db_pct"] - md_non["d10b"] / 7.0) <= 0.1
    assert (non_row["s_wp"], non_row["wp_s"]) == (md_non["s_wp"], md_non["wp_s"])

    # Also verify Default + Shifted == All
    def_row, shf_row = slice_map["Default"], slice_map["Shifted"]
    assert abs(def_row["d3_pct"] * 5 + shf_row["d3_pct"] * 5 - md_all["d3"]) <= 0.5
    assert abs(def_row["da_pct"] * 5 + shf_row["da_pct"] * 5 - md_all["d10a"]) <= 0.5
    assert abs(def_row["db_pct"] * 5 + shf_row["db_pct"] * 5 - md_all["d10b"]) <= 0.5
    assert def_row["s_wp"] + shf_row["s_wp"] == md_all["s_wp"]
    assert def_row["wp_s"] + shf_row["wp_s"] == md_all["wp_s"]

    return {"status": "PASS", "all": md_all, "bib": md_bib, "non_bib": md_non}


def assert_paired_eval_summary_consistent(summary: Dict[str, Any]) -> None:
    """Generic consistency assertion for any D11 closed-loop per-task + aggregate summary dict."""
    for bm in ("combination", "chain"):
        if bm not in summary:
            continue
        b = summary[bm]
        models = b.get("models", {})
        for mkey, mdata in models.items():
            per_task = mdata.get("per_task", {})
            if not per_task:
                continue
            tot_n = sum(int(v["n"]) for v in per_task.values())
            tot_succ = sum(int(v["succ"]) for v in per_task.values())
            assert tot_n == int(mdata["n"]), f"{bm}/{mkey}: sum(task n)={tot_n} != {mdata['n']}"
            assert tot_succ == int(mdata["succ"]), f"{bm}/{mkey}: sum(task succ)={tot_succ} != {mdata['succ']}"
            assert abs(mdata["sr_pct"] - 100.0 * tot_succ / tot_n) <= 0.05
            if "default_succ" in mdata and "shifted_succ" in mdata:
                assert int(mdata["default_succ"]) + int(mdata["shifted_succ"]) == tot_succ

        for cmp_key, cmp_data in b.get("paired", {}).items():
            if "per_task" in cmp_data:
                s_n10 = sum(int(v["n10"]) for v in cmp_data["per_task"].values())
                s_n01 = sum(int(v["n01"]) for v in cmp_data["per_task"].values())
                assert s_n10 == int(cmp_data["all"]["n10"]), f"{bm}/{cmp_key}: sum(n10) mismatch"
                assert s_n01 == int(cmp_data["all"]["n01"]), f"{bm}/{cmp_key}: sum(n01) mismatch"


def main() -> None:
    p = argparse.ArgumentParser(description="Verify D10.1 / D11 report arithmetic consistency.")
    p.add_argument("--check-d101", action="store_true")
    p.add_argument("--check-d11-json", type=Path, default=None)
    args = p.parse_args()

    if args.check_d101:
        d101 = REPO_ROOT / "exp_d/d10_1"
        res = assert_d101_report_markdown_consistent(
            report_path=d101 / "REPORT.md",
            audit_json_path=d101 / "outputs/phase0a/phase0a_closed_loop_audit.json",
            combo_csv_path=d101 / "outputs/tables/table_0a_combo_tasks.csv",
        )
        print(f"[Consistency PASS] D10.1 REPORT.md == JSON == CSV: {json.dumps(res)}")

    if args.check_d11_json is not None:
        data = json.loads(args.check_d11_json.read_text())
        assert_paired_eval_summary_consistent(data)
        print(f"[Consistency PASS] D11 summary JSON verified: {args.check_d11_json}")


if __name__ == "__main__":
    main()
