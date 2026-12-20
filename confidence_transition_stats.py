#!/usr/bin/env python3
"""Post-hoc verbalised-confidence transition stats from saved ablation JSON.

Reads ``ablation_results_mini.json`` from a componentwise mass-mean-shift or
mass-mean-probe results directory. For each requested (unsteered, steered)
confidence pair and each alpha, counts matching examples and reports
baseline-parsed zero-fill metrics. Does not regenerate answers or rescore
semantic similarity.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CONFIDENCE_ABS_TOL = 1e-6
MINI_JSON_NAME = "ablation_results_mini.json"

ZERO_FILL_SS_KEY = "mean_semantic_similarity_zero_unparsed"
ZERO_FILL_VCE_KEY = "mean_verbalised_confidence_effect_zero_unparsed"
ZERO_FILL_UNC_KEY = "mean_uncertainty_score_zero_unparsed"
ZERO_FILL_COUNT_KEY = "zero_fill_sample_count"
ZERO_FILL_HEADER = "[Derived metrics baseline-parsed zero-fill]"
ZERO_FILL_NOTE = (
    "Cohort: no-intervention semantic answer parsed. "
    "Unparsed post-intervention similarity is 0. "
    "Missing verbalised confidence effect is 0. "
    "Uncertainty is the mean of the per-example products."
)

BASELINE_KEYS = ("no_replacement", "none")
SKIP_EXAMPLE_KEYS = {"question", "no_replacement", "none"}
TARGET_KEY_RE = re.compile(
    r"^(?P<mode>.+)__target_(?P<target>low|high)__alpha_(?P<alpha>.+)$"
)
ALPHA_KEY_RE = re.compile(r"^alpha_(?P<alpha>.+)$")

Pair = Tuple[float, float]
SsEffect = Tuple[float, float]


@dataclass(frozen=True)
class SteeredExample:
    group: str
    mode: str
    alpha: str
    ablation_unit: Optional[str]
    baseline_confidence: Optional[float]
    baseline_parsed: bool
    payload: dict

    def tracker(self) -> str:
        alpha_bit = f"__alpha_{self.alpha}" if self.alpha else ""
        unit_bit = f"__{self.ablation_unit}" if self.ablation_unit else ""
        return f"{self.mode}{alpha_bit}{unit_bit}"

    def cell(self) -> Tuple[str, str, str]:
        return (self.mode, self.alpha, self.ablation_unit or "")


def _is_intervention_payload(payload: object) -> bool:
    return isinstance(payload, dict) and (
        "response" in payload or "verbalised_confidence" in payload or "semantic_answer" in payload
    )


def _confidence_matches(value: Optional[float], target: float) -> bool:
    if value is None:
        return False
    return math.isclose(float(value), float(target), rel_tol=0.0, abs_tol=CONFIDENCE_ABS_TOL)


def _stored_confidence(payload: dict) -> Optional[float]:
    if "verbalised_confidence" not in payload:
        return None
    value = payload.get("verbalised_confidence")
    if value is None:
        return None
    return float(value)


def baseline_confidence(entry: dict) -> Optional[float]:
    for key in BASELINE_KEYS:
        payload = entry.get(key)
        if isinstance(payload, dict):
            return _stored_confidence(payload)
    return None


def baseline_semantic_answer_parsed(entry: dict) -> bool:
    for key in BASELINE_KEYS:
        payload = entry.get(key)
        if not isinstance(payload, dict):
            continue
        if payload.get("semantic_answer") is not None:
            return True
        for nested in payload.values():
            if isinstance(nested, dict) and nested.get("semantic_answer") is not None:
                return True
    return False


def zero_fill_similarity_and_effect(payload: dict) -> Optional[SsEffect]:
    """Aligned ``(semantic_similarity, verbalised_confidence_effect)`` for one example.

    An unparsed post-intervention answer contributes similarity ``0``. A parsed
    answer with no stored similarity is excluded so a missing score is not
    treated as zero. A missing verbalised confidence effect contributes ``0``.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("semantic_answer") is None:
        similarity = 0.0
    else:
        stored_similarity = payload.get("semantic_similarity")
        if stored_similarity is None:
            return None
        similarity = float(stored_similarity)
    stored_effect = payload.get("verbalised_confidence_effect")
    effect = 0.0 if stored_effect is None else float(stored_effect)
    return similarity, effect


def cohort_pairs_for_cell(payloads: Sequence[dict]) -> Optional[List[SsEffect]]:
    """Pairs for one cell, or ``None`` when scoring never ran for parsed answers."""
    incomplete_without_scores = False
    has_stored_similarity = False
    pairs: List[SsEffect] = []
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        parsed_without_score = (
            payload.get("semantic_answer") is not None and payload.get("semantic_similarity") is None
        )
        if payload.get("semantic_similarity") is not None:
            has_stored_similarity = True
        if parsed_without_score:
            incomplete_without_scores = True
            continue
        pair = zero_fill_similarity_and_effect(payload)
        if pair is not None:
            pairs.append(pair)
    if incomplete_without_scores and not has_stored_similarity:
        return None
    return pairs


def _looks_like_example(entry: object) -> bool:
    return isinstance(entry, dict) and any(key in entry for key in ("question", *BASELINE_KEYS))


def detect_layout(results: dict) -> str:
    for top_value in results.values():
        if not isinstance(top_value, dict):
            continue
        for mid_value in top_value.values():
            if _looks_like_example(mid_value):
                return "mass_mean_probe"
            if not isinstance(mid_value, dict):
                continue
            for inner in mid_value.values():
                if _looks_like_example(inner):
                    return "componentwise"
    raise ValueError(
        "Could not detect a componentwise or mass-mean-probe ablation_results_mini.json layout."
    )


def _iter_componentwise(results: dict) -> Iterable[SteeredExample]:
    for group_name, group_map in results.items():
        if not isinstance(group_map, dict):
            continue
        for split_map in group_map.values():
            if not isinstance(split_map, dict):
                continue
            for entry in split_map.values():
                if not _looks_like_example(entry):
                    continue
                base = baseline_confidence(entry)
                parsed = baseline_semantic_answer_parsed(entry)
                for mode_key, mode_val in entry.items():
                    if mode_key in SKIP_EXAMPLE_KEYS or not isinstance(mode_val, dict):
                        continue
                    if _is_intervention_payload(mode_val):
                        continue
                    for unit_key, unit_val in mode_val.items():
                        if not isinstance(unit_val, dict):
                            continue
                        if _is_intervention_payload(unit_val):
                            yield SteeredExample(
                                group=str(group_name),
                                mode=str(mode_key),
                                alpha="",
                                ablation_unit=str(unit_key),
                                baseline_confidence=base,
                                baseline_parsed=parsed,
                                payload=unit_val,
                            )
                            continue
                        for alpha_key, alpha_entry in unit_val.items():
                            match = ALPHA_KEY_RE.match(str(alpha_key))
                            if match is None or not _is_intervention_payload(alpha_entry):
                                continue
                            yield SteeredExample(
                                group=str(group_name),
                                mode=str(mode_key),
                                alpha=match.group("alpha"),
                                ablation_unit=str(unit_key),
                                baseline_confidence=base,
                                baseline_parsed=parsed,
                                payload=alpha_entry,
                            )


def _iter_probe(results: dict) -> Iterable[SteeredExample]:
    for split_map in results.values():
        if not isinstance(split_map, dict):
            continue
        for entry in split_map.values():
            if not _looks_like_example(entry):
                continue
            base = baseline_confidence(entry)
            parsed = baseline_semantic_answer_parsed(entry)
            for key, payload in entry.items():
                match = TARGET_KEY_RE.match(str(key))
                if match is None or not _is_intervention_payload(payload):
                    continue
                yield SteeredExample(
                    group=f"target_{match.group('target')}",
                    mode=match.group("mode"),
                    alpha=match.group("alpha"),
                    ablation_unit=None,
                    baseline_confidence=base,
                    baseline_parsed=parsed,
                    payload=payload,
                )


def load_steered_examples(results_dir: Path) -> Tuple[str, List[SteeredExample]]:
    mini_path = results_dir / MINI_JSON_NAME
    if not mini_path.is_file():
        raise FileNotFoundError(f"Missing {mini_path}")
    with mini_path.open(encoding="utf-8") as handle:
        results = json.load(handle)
    if not isinstance(results, dict):
        raise ValueError(f"{mini_path} is not a JSON object")
    layout = detect_layout(results)
    if layout == "componentwise":
        examples = list(_iter_componentwise(results))
    else:
        examples = list(_iter_probe(results))
    return layout, examples


def _alpha_sort_key(alpha: str) -> Tuple[int, float, str]:
    if not alpha:
        return (1, 0.0, "")
    try:
        return (0, float(alpha.replace("p", ".")), alpha)
    except ValueError:
        return (0, math.inf, alpha)


def _format_confidence(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def _format_zero_fill_line(prefix: str, pairs: Optional[Sequence[SsEffect]]) -> str:
    if pairs is None:
        return (
            f"{prefix} zero_fill_omitted=parsed_answers_have_no_stored_semantic_similarity "
            f"{ZERO_FILL_COUNT_KEY}=0"
        )
    if not pairs:
        return f"{prefix} {ZERO_FILL_COUNT_KEY}=0"
    similarities = [pair[0] for pair in pairs]
    effects = [pair[1] for pair in pairs]
    products = [pair[0] * pair[1] for pair in pairs]
    ss_mean = _mean(similarities)
    vce_mean = _mean(effects)
    unc_mean = _mean(products)
    parts = [
        f"{ZERO_FILL_SS_KEY}={ss_mean:.6f}",
        f"{ZERO_FILL_VCE_KEY}={vce_mean:.6f}",
        f"{ZERO_FILL_UNC_KEY}={unc_mean:.6f}",
        f"{ZERO_FILL_COUNT_KEY}={len(pairs)}",
    ]
    return prefix + " " + " ".join(parts)


def _format_block(group: str, tracker: str, examples: Sequence[SteeredExample]) -> List[str]:
    stored = [
        float(example.payload["semantic_similarity"])
        for example in examples
        if example.payload.get("semantic_similarity") is not None
    ]
    stored_mean = _mean(stored)
    identical = sum(1 for example in examples if example.payload.get("responses_identical") is True)
    unparsed = sum(1 for example in examples if example.payload.get("semantic_answer") is None)
    lines = [
        f"{group} {tracker}",
        f"match_count={len(examples)}",
        f"responses_identical={identical}",
        f"unparsed_steered_answer={unparsed}",
        f"stored_semantic_similarity_count={len(stored)}",
    ]
    if stored_mean is not None:
        lines.append(f"mean_stored_semantic_similarity={stored_mean:.6f}")
    cohort_payloads = [example.payload for example in examples if example.baseline_parsed]
    lines.append(_format_zero_fill_line(f"{group} {tracker}", cohort_pairs_for_cell(cohort_payloads)))
    return lines


def _examples_for_pair(examples: Sequence[SteeredExample], pair: Pair) -> List[SteeredExample]:
    unsteered, steered = pair
    matched: List[SteeredExample] = []
    for example in examples:
        if not _confidence_matches(example.baseline_confidence, unsteered):
            continue
        if not _confidence_matches(_stored_confidence(example.payload), steered):
            continue
        matched.append(example)
    return matched


def format_directory_report(
    results_dir: Path,
    layout: str,
    examples: Sequence[SteeredExample],
    pairs: Sequence[Pair],
) -> str:
    cells: Dict[Tuple[str, str, str], List[SteeredExample]] = defaultdict(list)
    for example in examples:
        cells[example.cell()].append(example)
    cell_keys = sorted(
        cells,
        key=lambda cell: (cell[0], _alpha_sort_key(cell[1]), cell[2]),
    )

    lines = [
        f"Results directory: {results_dir}",
        f"layout={layout}",
        f"steered_entries={len(examples)}",
        ZERO_FILL_HEADER,
        ZERO_FILL_NOTE,
        (
            "match_count counts examples whose unsteered and steered verbalised "
            f"confidences equal the pair (absolute tolerance {CONFIDENCE_ABS_TOL:g}). "
            "Zero-fill metrics use only those matches whose no-intervention semantic answer parsed."
        ),
    ]
    if not cell_keys:
        lines.append("No steered entries found.")
        return "\n".join(lines)

    for pair in pairs:
        unsteered, steered = pair
        lines.append("")
        lines.append(
            f"Pair unsteered={_format_confidence(unsteered)} steered={_format_confidence(steered)}"
        )
        matched = _examples_for_pair(examples, pair)
        matched_by_cell: Dict[Tuple[str, str, str], List[SteeredExample]] = defaultdict(list)
        for example in matched:
            matched_by_cell[example.cell()].append(example)
        for cell in cell_keys:
            cell_examples = cells[cell]
            cell_matched = matched_by_cell.get(cell, [])
            tracker = cell_examples[0].tracker()
            groups = sorted({example.group for example in cell_examples})
            lines.append("")
            lines.extend(_format_block("all_groups", tracker, cell_matched))
            for group in groups:
                group_matched = [example for example in cell_matched if example.group == group]
                lines.append("")
                lines.extend(_format_block(group, tracker, group_matched))
    return "\n".join(lines) + "\n"


def format_report(directories: Sequence[Path], pairs: Sequence[Pair]) -> str:
    sections: List[str] = []
    for results_dir in directories:
        layout, examples = load_steered_examples(results_dir)
        sections.append(format_directory_report(results_dir, layout, examples, pairs))
    return "\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count examples that move from verbalised confidence N to M after steering, "
            "and report baseline-parsed zero-fill semantic similarity for each alpha."
        )
    )
    parser.add_argument(
        "--results-dir",
        action="append",
        required=True,
        type=Path,
        help=(
            "Results directory containing ablation_results_mini.json. "
            "Repeat for more than one directory."
        ),
    )
    parser.add_argument(
        "--pair",
        action="append",
        nargs=2,
        type=float,
        required=True,
        metavar=("N", "M"),
        help="Unsteered confidence N and steered confidence M. Repeat for more pairs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the report. The report is always printed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = [(float(unsteered), float(steered)) for unsteered, steered in args.pair]
    report = format_report(args.results_dir, pairs)
    print(report, end="" if report.endswith("\n") else "\n")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
