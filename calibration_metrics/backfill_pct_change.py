#!/usr/bin/env python3
"""Add percent change from the unsteered calibration scores to saved steered runs.

Reads each ``summary.json`` under
``calibration_metrics/results/run_calibration_metrics_steered`` and writes
``pct_change_vs_baseline`` for ECE, MCE, and Brier. The same numbers are
inserted into the parent and per-alpha ``config.txt`` files. A lower error
than the unsteered run is a negative percent.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

SCORE_KEYS = ("ece", "mce", "brier")
RESULTS_ROOT = (
    Path(__file__).resolve().parent / "results" / "run_calibration_metrics_steered"
)


def _pct_change(score, baseline) -> Optional[float]:
    if score is None or baseline is None:
        return None
    baseline_value = float(baseline)
    if baseline_value == 0.0:
        return None
    return 100.0 * (float(score) - baseline_value) / baseline_value


def _attach_block(block: dict, baseline_block: Optional[dict], *, is_baseline: bool) -> bool:
    existing = block.get("pct_change_vs_baseline")
    change: Dict[str, Optional[float]] = {}
    for key in SCORE_KEYS:
        if is_baseline:
            change[key] = 0.0 if block.get(key) is not None else None
        else:
            baseline_score = None if baseline_block is None else baseline_block.get(key)
            change[key] = _pct_change(block.get(key), baseline_score)
    block["pct_change_vs_baseline"] = change
    return existing != change


def _baseline_summary(alphas: List[dict]) -> dict:
    for summary in alphas:
        if summary.get("directory") == "alpha_0" or float(summary.get("alpha", 1.0)) == 0.0:
            return summary
    raise ValueError("No unsteered alpha_0 summary.")


def _attach(parent: dict) -> bool:
    alphas = parent["alphas"]
    baseline = _baseline_summary(alphas)
    changed = False
    for summary in alphas:
        is_baseline = summary is baseline
        for judge, block in summary["metrics"].items():
            baseline_block = baseline["metrics"].get(judge)
            changed = _attach_block(block, baseline_block, is_baseline=is_baseline) or changed
        preserved = summary.get("preserved_subset")
        if not preserved:
            continue
        for judge, block in preserved["metrics"].items():
            baseline_block = baseline["metrics"].get(judge)
            changed = _attach_block(block, baseline_block, is_baseline=False) or changed
    return changed


def _fmt(value) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.6f}"


def _metric_lines(title: str, block: dict) -> List[str]:
    lines = [
        title,
        f"  n={block['n']}",
        f"  accuracy={_fmt(block['accuracy'])}",
        f"  ECE={_fmt(block['ece'])}",
        f"  MCE={_fmt(block['mce'])}",
        f"  Brier={_fmt(block['brier'])}",
        f"  AUROC={_fmt(block['auroc'])}",
    ]
    change = block.get("pct_change_vs_baseline") or {}
    lines.extend(
        [
            f"  ECE_pct_change_vs_baseline={_fmt(change.get('ece'))}",
            f"  MCE_pct_change_vs_baseline={_fmt(change.get('mce'))}",
            f"  Brier_pct_change_vs_baseline={_fmt(change.get('brier'))}",
        ]
    )
    return lines


def _parent_config(text: str, alphas: List[dict]) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    cut = next((i for i, line in enumerate(lines) if line.strip() == "Per-alpha calibration"), None)
    head = lines if cut is None else lines[:cut]
    while head and head[-1].strip() == "":
        head.pop()
    out = head + ["", "Per-alpha calibration", "---------------------"]
    for summary in alphas:
        out.append("")
        out.append(f"{summary['directory']} parsed={summary['n_parsed']}/{summary['n_attempted']}")
        for judge, block in summary["metrics"].items():
            out.extend(_metric_lines(judge, block))
        preserved = summary.get("preserved_subset")
        if preserved is not None:
            out.append(
                "preserved "
                f"n={preserved['n_preserved']} changed={preserved['n_changed']} "
                f"xverify_unparsed={preserved['n_xverify_unparsed']}"
            )
            for judge, block in preserved["metrics"].items():
                out.extend(_metric_lines(f"{judge} preserved", block))
    return "\n".join(out) + "\n"


def _alpha_config(text: str, summary: dict) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    cut = next((i for i, line in enumerate(lines) if line.strip() == "Metrics"), None)
    head = lines if cut is None else lines[:cut]
    while head and head[-1].strip() == "":
        head.pop()
    out = head + ["", "Metrics", "-------"]
    for judge, block in summary["metrics"].items():
        out.extend(_metric_lines(judge, block))
        out.append(f"  n_unparsed_judgement={block.get('n_unparsed_judgement', 0)}")
    preserved = summary.get("preserved_subset")
    if preserved is not None:
        out.extend(
            [
                "",
                "Preserved-answer subset",
                "-----------------------",
                f"n_preserved: {preserved['n_preserved']}",
                f"n_changed: {preserved['n_changed']}",
                f"n_xverify_unparsed: {preserved['n_xverify_unparsed']}",
            ]
        )
        for judge, block in preserved["metrics"].items():
            out.extend(_metric_lines(judge, block))
    return "\n".join(out) + "\n"


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def backfill_run(run_dir: Path) -> str:
    summary_path = run_dir / "summary.json"
    parent = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(parent.get("alphas"), list):
        return "skip"
    changed = _attach(parent)
    if not changed:
        return "skip"
    _write_json(summary_path, parent)
    config_path = run_dir / "config.txt"
    if config_path.is_file():
        config_path.write_text(_parent_config(config_path.read_text(encoding="utf-8"), parent["alphas"]), encoding="utf-8")
    for summary in parent["alphas"]:
        alpha_dir = run_dir / str(summary["directory"])
        alpha_summary = alpha_dir / "summary.json"
        if alpha_summary.is_file():
            _write_json(alpha_summary, summary)
        alpha_config = alpha_dir / "config.txt"
        if alpha_config.is_file():
            alpha_config.write_text(
                _alpha_config(alpha_config.read_text(encoding="utf-8"), summary),
                encoding="utf-8",
            )
    return "wrote"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    wrote = skipped = 0
    for summary_path in sorted(RESULTS_ROOT.glob("*/summary.json")):
        status = backfill_run(summary_path.parent)
        if status == "wrote":
            wrote += 1
            logging.info("Updated %s", summary_path.parent)
        else:
            skipped += 1
    logging.info("Backfill done: wrote=%d skip=%d", wrote, skipped)


if __name__ == "__main__":
    main()
