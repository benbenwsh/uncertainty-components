#!/usr/bin/env python3
"""Verbalised-confidence calibration with mass-mean steering.

Always generates an unsteered (alpha = 0) greedy Guess/Probability run first.
Each additional alpha adds ``+alpha * (high_mean - low_mean)`` on every question,
using ``generated_tokens_mean_replace``. Steering is either componentwise
(``--ablate_components``) or residual-stream (``--ablate_layers``), never both.
There is no low/high sign flip. Questions whose unsteered answer cannot be parsed
are dropped before any steered generation.

Results land in ``calibration_metrics/results/run_calibration_metrics_steered/<N>/``
with one ``alpha_*`` subdirectory per run, plus parent ``config.txt`` and
``summary.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = Path(__file__).resolve().parent
_SEM_UNC_ROOT = REPO_ROOT / "semantic_uncertainty"
for _path in (REPO_ROOT, _SCRIPT_DIR, _SEM_UNC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from blockwise_zero_ablation.run_blockwise_zero_ablation import (  # noqa: E402
    greedy_generate,
    load_eval_dataset,
    split_answerable_indices,
)
from calibration_metrics.run_calibration_metrics import (  # noqa: E402
    brier_score,
    expected_calibration_error,
    get_squad_binary_metric,
    maximum_calibration_error,
)
from componentwise_mass_mean_shift.run_componentwise_mass_mean_shift import (  # noqa: E402
    _keep_probability_first_token_in_packed_means,
    _packed_group_example_count,
    compute_high_minus_low_directions,
    greedy_generate_componentwise_mass_mean_shifted,
)
from componentwise_mean_ablation.run_componentwise_mean_ablation import (  # noqa: E402
    INTERVENTION_SITES,
    _to_torch_means,
    stream_group_means_and_eval_ids,
)
from headwise_mean_ablation.run_headwise_mean_ablation import (  # noqa: E402
    resolve_n_key_value_heads,
    selected_kv_heads_by_layer,
)
from headwise_zero_ablation.run_headwise_zero_ablation import (  # noqa: E402
    _sync_prefix_tokens_for_model,
    format_ablate_units,
    parse_ablate_units,
)
from layerwise_mean_ablation.run_mean_ablation import load_hooked_transformer  # noqa: E402
from mass_mean_probe.run_mass_mean_probe import (  # noqa: E402
    CONFIDENCE_PROMPT_LINGUISTIC,
    CONFIDENCE_PROMPT_NUMERIC,
    _format_alpha,
    compute_low_high_span_means_and_directions,
    configure_prefix_tokens_for_model as configure_mass_mean_prefix_tokens,
    greedy_generate_direction_perturbed,
    load_examples_h5,
    parse_ablate_layers,
    parse_mode_confidence_from_response,
    parse_semantic_answer_from_response,
)
from math_equivalence import hendrycks_correct  # noqa: E402
from semantic_similarity_metrics import (  # noqa: E402
    XVERIFY_BATCH_SIZE,
    XVERIFY_MAX_NEW_TOKENS,
    XVERIFY_MAX_PROMPT_TOKENS,
    SemanticSimilarityScorer,
    build_xverify_prompt,
    parse_xverify_judgement,
    release_cuda_cache,
)
from uncertainty.utils.eval_utils import auroc  # noqa: E402

ANSWER_METRICS = ("squad", "xverify", "hendrycks")
STEER_MODE = "generated_tokens_mean_replace"
CALIBRATION_SCORE_KEYS = ("ece", "mce", "brier")
RESIDUAL_DIRECTION_KEYS = (
    "prompt_mean",
    "guess",
    "sem_answer_mean",
    "probability",
    "probability_value_mean",
)
GENERATED_TOKEN_DIRECTION_SOURCE = "probability_prefix_first_token"


def _is_zero_alpha(alpha: float) -> bool:
    return _format_alpha(abs(float(alpha))) == "0"


def alpha_dirname(alpha: float) -> str:
    if _is_zero_alpha(alpha):
        return "alpha_0"
    return f"alpha_{_format_alpha(float(alpha))}"


def resolve_run_alphas(alphas: Sequence[float]) -> List[float]:
    """Unsteered alpha 0 first, then each distinct non-zero alpha in CLI order."""
    formatted: List[str] = []
    for alpha in alphas:
        formatted.append("0" if _is_zero_alpha(alpha) else _format_alpha(float(alpha)))
    if len(set(formatted)) != len(formatted):
        raise ValueError(f"Duplicate --alpha values are not allowed: {list(alphas)}")
    steered = [float(alpha) for alpha, label in zip(alphas, formatted) if label != "0"]
    return [0.0] + steered


def make_run_output_dir() -> str:
    base_dir = _SCRIPT_DIR / "results" / "run_calibration_metrics_steered"
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = [path.name for path in base_dir.iterdir() if path.is_dir() and path.name.isdigit()]
    run_idx = max((int(name) for name in existing), default=0) + 1
    run_dir = base_dir / str(run_idx)
    run_dir.mkdir(parents=True, exist_ok=True)
    return str(run_dir)


def attach_output_log(run_root: str) -> None:
    handler = logging.FileHandler(os.path.join(run_root, "output.log"), mode="w")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logging.getLogger().addHandler(handler)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return _jsonable(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_lines(path: str, lines: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")


def _metric_block(
    confidences: Sequence[float],
    correctness: Sequence[float],
    *,
    n_bins: int,
) -> dict:
    conf_arr = np.asarray(list(confidences), dtype=np.float64)
    corr_arr = np.asarray(list(correctness), dtype=np.float64)
    n = int(conf_arr.shape[0])
    if n == 0:
        return {
            "n": 0,
            "accuracy": None,
            "ece": None,
            "mce": None,
            "brier": None,
            "auroc": None,
        }
    if n >= 2 and len(np.unique(corr_arr)) > 1:
        auroc_score: Optional[float] = float(auroc(corr_arr, conf_arr))
    else:
        auroc_score = None
    return {
        "n": n,
        "accuracy": float(np.mean(corr_arr)),
        "ece": float(expected_calibration_error(conf_arr, corr_arr, n_bins=n_bins)),
        "mce": float(maximum_calibration_error(conf_arr, corr_arr, n_bins=n_bins)),
        "brier": float(brier_score(conf_arr, corr_arr)),
        "auroc": auroc_score,
    }


def _pairs_for_judge(records: Sequence[dict], judge: str) -> tuple[list[float], list[float]]:
    confidences: List[float] = []
    correctness: List[float] = []
    for record in records:
        if not record["parsed"]:
            continue
        label = record["correctness"].get(judge)
        confidence = record["verbalised_confidence"]
        if label is None or confidence is None:
            continue
        confidences.append(float(confidence))
        correctness.append(float(label))
    return confidences, correctness


def _format_metric_lines(title: str, block: dict) -> List[str]:
    def _fmt(value) -> str:
        if value is None:
            return "nan"
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    lines = [
        title,
        f"  n={block['n']}",
        f"  accuracy={_fmt(block['accuracy'])}",
        f"  ECE={_fmt(block['ece'])}",
        f"  MCE={_fmt(block['mce'])}",
        f"  Brier={_fmt(block['brier'])}",
        f"  AUROC={_fmt(block['auroc'])}",
    ]
    change = block.get("pct_change_vs_baseline")
    if isinstance(change, dict):
        lines.extend(
            [
                f"  ECE_pct_change_vs_baseline={_fmt(change.get('ece'))}",
                f"  MCE_pct_change_vs_baseline={_fmt(change.get('mce'))}",
                f"  Brier_pct_change_vs_baseline={_fmt(change.get('brier'))}",
            ]
        )
    return lines


def _pct_change(score, baseline) -> Optional[float]:
    """Percent change from the unsteered score. A lower error is negative."""
    if score is None or baseline is None:
        return None
    baseline_value = float(baseline)
    if baseline_value == 0.0:
        return None
    return 100.0 * (float(score) - baseline_value) / baseline_value


def _attach_pct_change(block: dict, baseline_block: Optional[dict], *, is_baseline: bool) -> None:
    change: Dict[str, Optional[float]] = {}
    for key in CALIBRATION_SCORE_KEYS:
        if is_baseline:
            change[key] = 0.0 if block.get(key) is not None else None
        else:
            baseline_score = None if baseline_block is None else baseline_block.get(key)
            change[key] = _pct_change(block.get(key), baseline_score)
    block["pct_change_vs_baseline"] = change


def _attach_summary_pct_change(summary: dict, baseline_summary: dict) -> None:
    is_baseline = _is_zero_alpha(summary["alpha"])
    for judge, block in summary["metrics"].items():
        baseline_block = baseline_summary["metrics"].get(judge)
        _attach_pct_change(block, baseline_block, is_baseline=is_baseline)
    preserved = summary.get("preserved_subset")
    if preserved is None:
        return
    for judge, block in preserved["metrics"].items():
        baseline_block = baseline_summary["metrics"].get(judge)
        _attach_pct_change(block, baseline_block, is_baseline=False)


def _metric_series(
    alpha_summaries: Sequence[dict],
    judges: Sequence[str],
    *,
    score_key: str,
    include_preserved: bool,
) -> Dict[str, List[tuple[float, Optional[float]]]]:
    series: Dict[str, List[tuple[float, Optional[float]]]] = {judge: [] for judge in judges}
    if include_preserved:
        for judge in judges:
            series[f"{judge} preserved"] = []
    for summary in alpha_summaries:
        alpha_value = float(summary["alpha"])
        for judge in judges:
            block = summary["metrics"][judge]
            series[judge].append((alpha_value, block.get(score_key)))
            preserved = summary.get("preserved_subset")
            if preserved is not None:
                preserved_block = preserved["metrics"][judge]
                series[f"{judge} preserved"].append((alpha_value, preserved_block.get(score_key)))
    return series


def _pct_change_series(
    alpha_summaries: Sequence[dict],
    judges: Sequence[str],
    *,
    score_key: str,
    include_preserved: bool,
) -> Dict[str, List[tuple[float, Optional[float]]]]:
    series: Dict[str, List[tuple[float, Optional[float]]]] = {judge: [] for judge in judges}
    if include_preserved:
        for judge in judges:
            series[f"{judge} preserved"] = []
    for summary in alpha_summaries:
        alpha_value = float(summary["alpha"])
        for judge in judges:
            change = summary["metrics"][judge].get("pct_change_vs_baseline") or {}
            series[judge].append((alpha_value, change.get(score_key)))
            preserved = summary.get("preserved_subset")
            if preserved is not None:
                preserved_change = preserved["metrics"][judge].get("pct_change_vs_baseline") or {}
                series[f"{judge} preserved"].append((alpha_value, preserved_change.get(score_key)))
    return series


def _bin_points(
    confidences: Sequence[float],
    correctness: Sequence[float],
    n_bins: int,
) -> List[tuple[float, float, int]]:
    conf_arr = np.asarray(list(confidences), dtype=np.float64)
    corr_arr = np.asarray(list(correctness), dtype=np.float64)
    if conf_arr.size == 0:
        return []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    points: List[tuple[float, float, int]] = []
    for index in range(n_bins):
        if index == n_bins - 1:
            mask = (conf_arr >= edges[index]) & (conf_arr <= edges[index + 1])
        else:
            mask = (conf_arr >= edges[index]) & (conf_arr < edges[index + 1])
        if not np.any(mask):
            continue
        points.append(
            (
                float(np.mean(conf_arr[mask])),
                float(np.mean(corr_arr[mask])),
                int(np.sum(mask)),
            )
        )
    return points


def _plot_reliability(
    path: str,
    *,
    title: str,
    confidences: Sequence[float],
    correctness: Sequence[float],
    n_bins: int,
) -> None:
    points = _bin_points(confidences, correctness, n_bins)
    if not points:
        return
    fig, axis = plt.subplots(figsize=(5.5, 5.0))
    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="0.5", label="perfect")
    axis.plot(
        [point[0] for point in points],
        [point[1] for point in points],
        marker="o",
        label="bin accuracy",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Mean verbalised confidence")
    axis.set_ylabel("Accuracy")
    axis.set_title(title)
    axis.legend(frameon=False)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_metric_vs_alpha(
    path: str,
    *,
    ylabel: str,
    series: Dict[str, List[tuple[float, Optional[float]]]],
) -> None:
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    drew = False
    for label, points in series.items():
        xs = [alpha for alpha, value in points if value is not None]
        ys = [value for _alpha, value in points if value is not None]
        if not xs:
            continue
        drew = True
        axis.plot(xs, ys, marker="o", label=label)
    if not drew:
        plt.close(fig)
        return
    axis.set_xlabel("alpha")
    axis.set_ylabel(ylabel)
    axis.set_title(ylabel + " vs alpha")
    axis.legend(frameon=False)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _score_xverify_optional(
    scorer: SemanticSimilarityScorer,
    questions: Sequence[str],
    outputs: Sequence[str],
    references: Sequence[str],
) -> List[Optional[float]]:
    """xVerify scores. Unparseable judgements stay None instead of becoming 0."""
    if not questions:
        return []
    tokenizer, model = scorer._xverify()
    prompts = [
        build_xverify_prompt(question, output, reference)
        for question, output, reference in zip(questions, outputs, references)
    ]
    scores: List[Optional[float]] = []
    for start in range(0, len(prompts), XVERIFY_BATCH_SIZE):
        batch = prompts[start : start + XVERIFY_BATCH_SIZE]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=XVERIFY_MAX_PROMPT_TOKENS,
        )
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=XVERIFY_MAX_NEW_TOKENS,
                do_sample=False,
            )
        prompt_width = int(inputs["input_ids"].shape[1])
        for row in output_ids:
            text = tokenizer.decode(row[prompt_width:], skip_special_tokens=True)
            parsed = parse_xverify_judgement(text)
            if parsed is None:
                logging.warning("Unparseable xVerify judgement %r", text)
            scores.append(None if parsed is None else float(parsed))
    return scores


def _gold_text(gold_label: Sequence[str]) -> str:
    parts = [str(text).strip() for text in gold_label if str(text).strip()]
    return " | ".join(parts)


def _question_text(example: dict, dataset_name: str) -> str:
    question = example["question"]
    context = example.get("context", "") or ""
    if dataset_name == "svamp" and context:
        question = context + " " + question
    return question


def _squad_example(example: dict) -> dict:
    answers = example["answers"]
    answer_start = answers.get("answer_start", []) if hasattr(answers, "get") else []
    if answer_start is None:
        answer_start = []
    return {
        "id": example["id"],
        "answers": {
            "text": [str(text) for text in answers["text"]],
            "answer_start": list(answer_start),
        },
    }


def _record_key(example_id: str, index: int, used: set[str]) -> str:
    key = str(example_id)
    if key in used:
        key = f"{key}__{index}"
    used.add(key)
    return key


def _new_record(
    *,
    key: str,
    example_id: str,
    question: str,
    gold_label: List[str],
    squad_example: dict,
) -> dict:
    return {
        "key": key,
        "id": example_id,
        "question": question,
        "gold_label": gold_label,
        "squad_example": squad_example,
        "response": None,
        "parsed_answer": None,
        "verbalised_confidence": None,
        "parsed": False,
        "correctness": {},
        "answer_preserved": None,
        "baseline_parsed_answer": None,
    }


def _apply_generation(record: dict, response: str, *, linguistic: bool) -> None:
    parsed_answer, confidence = _parse_response(response, linguistic=linguistic)
    record["response"] = response
    record["parsed_answer"] = parsed_answer
    record["verbalised_confidence"] = confidence
    record["parsed"] = parsed_answer is not None and confidence is not None


def _parse_response(response: str, *, linguistic: bool) -> tuple[Optional[str], Optional[float]]:
    answer = parse_semantic_answer_from_response(
        response,
        linguistic_confidence_prompt=linguistic,
    )
    confidence = parse_mode_confidence_from_response(response, linguistic_prompt=linguistic)
    return answer, confidence


def _score_string_judges(records: Sequence[dict], judges: Sequence[str], squad_metric) -> None:
    for record in records:
        if not record["parsed"]:
            continue
        if "squad" in judges:
            record["correctness"]["squad"] = float(
                squad_metric(record["parsed_answer"], record["squad_example"])
            )
        if "hendrycks" in judges:
            record["correctness"]["hendrycks"] = float(
                hendrycks_correct(record["parsed_answer"], record["gold_label"])
            )


def _summarize_alpha(
    records: Sequence[dict],
    *,
    alpha: float,
    steered: bool,
    judges: Sequence[str],
    n_bins: int,
    preserved_flag: bool,
    n_attempted: int,
) -> dict:
    n_parsed = sum(1 for record in records if record["parsed"])
    n_unparsed = n_attempted - n_parsed
    metrics = {}
    judge_unparsed = {}
    for judge in judges:
        confidences, correctness = _pairs_for_judge(records, judge)
        block = _metric_block(confidences, correctness, n_bins=n_bins)
        if judge == "xverify":
            block["n_unparsed_judgement"] = sum(
                1
                for record in records
                if record["parsed"] and record["correctness"].get("xverify") is None
            )
        else:
            block["n_unparsed_judgement"] = 0
        metrics[judge] = block
        judge_unparsed[judge] = block["n_unparsed_judgement"]

    preserved_subset = None
    if steered and preserved_flag:
        preserved_records = [
            record for record in records if record["parsed"] and record["answer_preserved"] == 1.0
        ]
        preserved_metrics = {}
        for judge in judges:
            confidences, correctness = _pairs_for_judge(preserved_records, judge)
            preserved_metrics[judge] = _metric_block(confidences, correctness, n_bins=n_bins)
        preserved_subset = {
            "n_preserved": len(preserved_records),
            "n_changed": sum(
                1 for record in records if record["parsed"] and record["answer_preserved"] == 0.0
            ),
            "n_xverify_unparsed": sum(
                1
                for record in records
                if record["parsed"] and record["answer_preserved"] is None
            ),
            "metrics": preserved_metrics,
        }

    return {
        "alpha": float(alpha),
        "directory": alpha_dirname(alpha),
        "steered": steered,
        "n_attempted": int(n_attempted),
        "n_parsed": int(n_parsed),
        "n_unparsed": int(n_unparsed),
        "metrics": metrics,
        "n_unparsed_judgement": judge_unparsed,
        "preserved_subset": preserved_subset,
    }


def _mini_payload(records: Sequence[dict], *, steered: bool) -> dict:
    payload = {}
    for record in records:
        item = {
            "id": record["id"],
            "question": record["question"],
            "gold_label": record["gold_label"],
            "response": record["response"],
            "parsed_answer": record["parsed_answer"],
            "verbalised_confidence": record["verbalised_confidence"],
            "parsed": record["parsed"],
            "correctness": record["correctness"] if record["parsed"] else None,
        }
        if steered:
            item["baseline_parsed_answer"] = record["baseline_parsed_answer"]
            item["answer_preserved"] = record["answer_preserved"]
        payload[record["key"]] = item
    return payload


def _config_lines_for_alpha(args, summary: dict, *, common_lines: Sequence[str]) -> List[str]:
    lines = [
        "Steered calibration run",
        "=======================",
        f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"alpha: {summary['alpha']}",
        f"steered: {summary['steered']}",
        f"n_attempted: {summary['n_attempted']}",
        f"n_parsed: {summary['n_parsed']}",
        f"n_unparsed: {summary['n_unparsed']}",
        *common_lines,
        "",
        "Metrics",
        "-------",
    ]
    for judge, block in summary["metrics"].items():
        lines.extend(_format_metric_lines(judge, block))
        lines.append(f"  n_unparsed_judgement={block.get('n_unparsed_judgement', 0)}")
    preserved = summary.get("preserved_subset")
    if preserved is not None:
        lines.extend(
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
            lines.extend(_format_metric_lines(judge, block))
    del args
    return lines


_COMPONENT_TOKEN_RE = re.compile(r"a\d+(?:\.h\d+)?|m\d+")


def _validate_component_syntax(spec: str) -> None:
    """Reject unknown component tokens before the language model is loaded."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("--ablate_components must list at least one component.")
    for token in raw.split(","):
        item = token.strip()
        if not item or _COMPONENT_TOKEN_RE.fullmatch(item) is None:
            raise ValueError(
                f"Invalid component {item!r}. Expected a<layer> (e.g. a24), "
                "a<layer>.h<head> (e.g. a24.h5), or m<layer> (e.g. m30)."
            )


def _require_existing_file(path: str, flag: str) -> None:
    if not os.path.isfile(path):
        raise ValueError(f"{flag} not found: {path}")


def _direction_group_ready(
    packed_means: dict,
    group_name: str,
    *,
    intervention_site: str,
    has_heads: bool,
    has_mlp: bool,
    has_attn: bool,
) -> List[str]:
    entry = packed_means[group_name]
    missing: List[str] = []
    if has_heads:
        key = "z_count" if intervention_site == "output" else "qkv_count"
        if int(entry.get(key, 0)) <= 0:
            missing.append(key)
    if has_mlp and int(entry.get("mlp_count", 0)) <= 0:
        missing.append("mlp_count")
    if has_attn and int(entry.get("attn_block_count", 0)) <= 0:
        missing.append("attn_block_count")
    return missing


def _load_direction(args, model, selected_heads_by_layer, mlp_layers, attn_block_layers):
    direction_path = args.direction_input_h5 or args.input_h5
    if args.direction_low_conf_threshold is None or args.direction_high_conf_threshold is None:
        raise ValueError(
            "--direction_low_conf_threshold and --direction_high_conf_threshold are required "
            "when --alpha contains a non-zero value."
        )
    low_thr = float(args.direction_low_conf_threshold)
    high_thr = float(args.direction_high_conf_threshold)
    if low_thr > high_thr:
        raise ValueError(
            f"Direction low threshold {low_thr} is above high threshold {high_thr}."
        )

    _sync_prefix_tokens_for_model(args.model_name)
    configure_mass_mean_prefix_tokens(args.model_name)
    if args.linguistic_confidence_prompt:
        import mass_mean_probe.run_mass_mean_probe as mass_mean_mod

        if not mass_mean_mod.CONFIDENCE_PREFIX_TOKENS:
            raise ValueError(
                "--linguistic_confidence_prompt requires a non-empty Confidence: prefix table "
                f"for --model_name={args.model_name!r}."
            )

    model_n_heads = int(model.cfg.n_heads)
    model_n_kv_heads = resolve_n_key_value_heads(model.cfg, model_n_heads)
    packed_means, _selected_ids, h5_example_count = stream_group_means_and_eval_ids(
        direction_path,
        selected_heads_by_layer=selected_heads_by_layer,
        mlp_layers=mlp_layers,
        attn_block_layers=attn_block_layers,
        n_heads=model_n_heads,
        n_kv_heads=model_n_kv_heads,
        d_head=int(model.cfg.d_head),
        d_model=int(model.cfg.d_model),
        expected_guess_tokens=args.expected_guess_tokens,
        expected_probability_tokens=args.expected_probability_tokens,
        expected_confidence_tokens=args.expected_confidence_tokens,
        linguistic_confidence_prompt=args.linguistic_confidence_prompt,
        low_conf_threshold=low_thr,
        high_conf_threshold=high_thr,
        split_id_to_index={"train": {}, "validation": {}},
        split_targets={"train": 0, "validation": 0},
        intervention_site=args.intervention_site,
    )
    if args.linguistic_confidence_prompt and args.direction_input_h5:
        _keep_probability_first_token_in_packed_means(packed_means)
        logging.info(
            "Linguistic + direction_input_h5: direction uses only the first probability token."
        )

    has_heads = bool(selected_heads_by_layer)
    has_mlp = bool(mlp_layers)
    has_attn = bool(attn_block_layers)
    for group_name in ("low_confidence", "high_confidence"):
        missing = _direction_group_ready(
            packed_means,
            group_name,
            intervention_site=args.intervention_site,
            has_heads=has_heads,
            has_mlp=has_mlp,
            has_attn=has_attn,
        )
        if missing or _packed_group_example_count(packed_means, group_name) <= 0:
            raise ValueError(
                f"Direction H5 {direction_path} has no usable {group_name} examples "
                f"for the selected components (missing={missing or ['group_count']}, "
                f"thresholds {low_thr}/{high_thr})."
            )

    low_count = _packed_group_example_count(packed_means, "low_confidence")
    high_count = _packed_group_example_count(packed_means, "high_confidence")
    logging.info(
        "Direction %s: low_conf=%d (<=%.3f), high_conf=%d (>=%.3f), examples=%d",
        direction_path,
        low_count,
        low_thr,
        high_count,
        high_thr,
        h5_example_count,
    )
    direction_packed = compute_high_minus_low_directions(packed_means)
    direction_torch = _to_torch_means(
        direction_packed,
        device=str(next(model.parameters()).device),
        torch_dtype=next(model.parameters()).dtype,
    )
    del packed_means, direction_packed
    gc.collect()
    return {
        "site": "components",
        "directions": direction_torch,
        "direction_path": direction_path,
        "low_threshold": low_thr,
        "high_threshold": high_thr,
        "low_count": low_count,
        "high_count": high_count,
        "h5_example_count": h5_example_count,
        "n_kv_heads": model_n_kv_heads,
    }


def _stripped_flag(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _validate_layer_spec_syntax(spec: str) -> None:
    """Reject a malformed layer spec before the language model is loaded."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("--ablate_layers must list at least one layer.")
    try:
        if "-" in raw and "," not in raw:
            start_text, end_text = raw.split("-", 1)
            start, end = int(start_text.strip()), int(end_text.strip())
            if end < start:
                raise ValueError(f"--ablate_layers range {raw!r} ends before it starts.")
            if start < 0:
                raise ValueError(f"Layer index {start} is negative.")
        else:
            layers = [int(part.strip()) for part in raw.split(",") if part.strip()]
            if not layers:
                raise ValueError("--ablate_layers must list at least one layer.")
            for layer_idx in layers:
                if layer_idx < 0:
                    raise ValueError(f"Layer index {layer_idx} is negative.")
    except ValueError as exc:
        if "invalid literal" in str(exc):
            raise ValueError(
                f"Invalid --ablate_layers {raw!r}. Expected an inclusive range "
                "'12-15' or a comma list '12,13,14'."
            ) from exc
        raise


def _load_residual_direction(args, model, ablate_layers: Sequence[int]) -> dict:
    direction_path = args.direction_input_h5 or args.input_h5
    if args.direction_low_conf_threshold is None or args.direction_high_conf_threshold is None:
        raise ValueError(
            "--direction_low_conf_threshold and --direction_high_conf_threshold are required "
            "when --alpha contains a non-zero value."
        )
    low_thr = float(args.direction_low_conf_threshold)
    high_thr = float(args.direction_high_conf_threshold)
    if low_thr > high_thr:
        raise ValueError(
            f"Direction low threshold {low_thr} is above high threshold {high_thr}."
        )

    probability_tokens = (
        int(args.expected_confidence_tokens)
        if args.linguistic_confidence_prompt
        else int(args.expected_probability_tokens)
    )
    examples_h5 = load_examples_h5(Path(direction_path))
    try:
        _mean_low, _mean_high, direction, low_ids, high_ids = compute_low_high_span_means_and_directions(
            examples_h5,
            ablate_layers,
            low_conf_threshold=low_thr,
            high_conf_threshold=high_thr,
            expected_probability_tokens=probability_tokens,
            expected_guess_tokens=int(args.expected_guess_tokens),
            new_h5_format=True,
            h5_res_indices=list(ablate_layers),
        )
        h5_example_count = len(examples_h5)
    finally:
        del examples_h5
        gc.collect()

    logging.info(
        "Residual direction %s: low_conf=%d (<=%.3f), high_conf=%d (>=%.3f), "
        "examples=%d, model_layers=%d, layers=%s, probability_rows=%d",
        direction_path,
        len(low_ids),
        low_thr,
        len(high_ids),
        high_thr,
        h5_example_count,
        int(model.cfg.n_layers),
        list(ablate_layers),
        probability_tokens,
    )
    return {
        "site": "residual",
        "directions": direction,
        "layers": [int(layer) for layer in ablate_layers],
        "direction_path": direction_path,
        "low_threshold": low_thr,
        "high_threshold": high_thr,
        "low_count": len(low_ids),
        "high_count": len(high_ids),
        "h5_example_count": h5_example_count,
    }


def _residual_span_deltas(
    direction: dict,
    layers: Sequence[int],
    *,
    alpha: float,
    device,
    dtype,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Scale the residual high-minus-low direction by +alpha at each display layer."""
    scale = float(alpha)
    deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    for layer_i, layer_idx in enumerate(layers):
        deltas[int(layer_idx)] = {
            key: torch.tensor(scale * direction[key][layer_i], device=device, dtype=dtype)
            for key in RESIDUAL_DIRECTION_KEYS
        }
    return deltas


def _generate_steered(args, model, record_stub: dict, alpha: float, direction_state: dict, units: dict) -> dict:
    prompt = (
        CONFIDENCE_PROMPT_LINGUISTIC if args.linguistic_confidence_prompt else CONFIDENCE_PROMPT_NUMERIC
    ) + record_stub["question"]
    if _is_zero_alpha(alpha):
        response, _decoded = greedy_generate(
            model=model,
            local_prompt=prompt,
            max_new_tokens=args.model_max_new_tokens,
            fwd_hooks=None,
        )
    elif direction_state.get("site") == "residual":
        parameter = next(model.parameters())
        response, _decoded = greedy_generate_direction_perturbed(
            model=model,
            local_prompt=prompt,
            max_new_tokens=args.model_max_new_tokens,
            layer_to_span_delta=_residual_span_deltas(
                direction_state["directions"],
                direction_state["layers"],
                alpha=float(alpha),
                device=parameter.device,
                dtype=parameter.dtype,
            ),
            mode=STEER_MODE,
            model_name=args.model_name,
            expected_guess_tokens=args.expected_guess_tokens,
            expected_probability_tokens=args.expected_probability_tokens,
            expected_confidence_tokens=args.expected_confidence_tokens,
            linguistic_confidence_prompt=args.linguistic_confidence_prompt,
            generated_tokens_source=GENERATED_TOKEN_DIRECTION_SOURCE,
        )
    else:
        response, _decoded = greedy_generate_componentwise_mass_mean_shifted(
            model=model,
            local_prompt=prompt,
            max_new_tokens=args.model_max_new_tokens,
            mode=STEER_MODE,
            model_name=args.model_name,
            intervention_site=args.intervention_site,
            selected_heads_by_layer=units["selected_heads_by_layer"],
            selected_kv_heads=units["selected_kv_heads"],
            mlp_layers=units["mlp_layers"],
            attn_block_layers=units["attn_block_layers"],
            directions=direction_state["directions"],
            expected_guess_tokens=args.expected_guess_tokens,
            expected_probability_tokens=args.expected_probability_tokens,
            expected_confidence_tokens=args.expected_confidence_tokens,
            linguistic_confidence_prompt=args.linguistic_confidence_prompt,
            broadcast_probability_first_token=bool(args.direction_input_h5)
            and bool(args.linguistic_confidence_prompt),
            signed_alpha=float(alpha),
        )
    record = _new_record(
        key=record_stub["key"],
        example_id=record_stub["id"],
        question=record_stub["question"],
        gold_label=record_stub["gold_label"],
        squad_example=record_stub["squad_example"],
    )
    record["baseline_parsed_answer"] = record_stub.get("parsed_answer")
    _apply_generation(record, response, linguistic=args.linguistic_confidence_prompt)
    return record


def _validate_args(args) -> List[float]:
    if args.answer_metrics is None or len(args.answer_metrics) == 0:
        raise ValueError("--answer_metrics must include at least one of squad, xverify, hendrycks.")
    if len(set(args.answer_metrics)) != len(args.answer_metrics):
        raise ValueError(f"Duplicate --answer_metrics values are not allowed: {args.answer_metrics}")
    unknown = [name for name in args.answer_metrics if name not in ANSWER_METRICS]
    if unknown:
        raise ValueError(
            f"Unknown --answer_metrics {unknown}. Expected one or more of {list(ANSWER_METRICS)}."
        )
    if "squad" in args.answer_metrics and args.dataset != "trivia_qa":
        raise ValueError(
            "--answer_metrics squad is only valid when --dataset is trivia_qa, "
            f"got {args.dataset!r}."
        )
    if "hendrycks" in args.answer_metrics and args.dataset != "math":
        raise ValueError(
            "--answer_metrics hendrycks is only valid when --dataset is math, "
            f"got {args.dataset!r}."
        )
    if args.n_bins < 1:
        raise ValueError(f"--n_bins must be >= 1, got {args.n_bins}.")
    if args.num_samples < 1:
        raise ValueError(f"--num_samples must be >= 1, got {args.num_samples}.")
    run_alphas = resolve_run_alphas([float(alpha) for alpha in args.alpha])
    needs_direction = any(not _is_zero_alpha(alpha) for alpha in run_alphas)
    components = _stripped_flag(args.ablate_components)
    layers = _stripped_flag(args.ablate_layers)
    if components and layers:
        raise ValueError(
            "--ablate_layers and --ablate_components cannot both be set; "
            "alpha applies to one steering site."
        )
    if layers:
        _validate_layer_spec_syntax(layers)
    if needs_direction:
        if not args.input_h5:
            raise ValueError("--input_h5 is required when --alpha contains a non-zero value.")
        _require_existing_file(args.input_h5, "--input_h5")
        if not components and not layers:
            raise ValueError(
                "A non-zero --alpha requires exactly one of --ablate_components or --ablate_layers."
            )
        if components:
            _validate_component_syntax(components)
        if args.direction_input_h5:
            _require_existing_file(args.direction_input_h5, "--direction_input_h5")
        if args.direction_low_conf_threshold is None or args.direction_high_conf_threshold is None:
            raise ValueError(
                "--direction_low_conf_threshold and --direction_high_conf_threshold are required "
                "when --alpha contains a non-zero value."
            )
        if float(args.direction_low_conf_threshold) > float(args.direction_high_conf_threshold):
            raise ValueError(
                "--direction_low_conf_threshold is above --direction_high_conf_threshold."
            )
    elif args.direction_input_h5:
        raise ValueError("--direction_input_h5 requires a non-zero --alpha.")
    return run_alphas


def _common_config_lines(
    args,
    *,
    resolved_units: str,
    resolved_layers: str,
    steering_site: str,
    direction_state: Optional[dict],
) -> List[str]:
    lines = [
        f"model_name: {args.model_name}",
        f"dataset: {args.dataset}",
        f"num_samples: {args.num_samples}",
        f"answerable_only: {args.answerable_only}",
        f"random_seed: {args.random_seed}",
        f"model_max_new_tokens: {args.model_max_new_tokens}",
        f"n_bins: {args.n_bins}",
        f"answer_metrics: {' '.join(args.answer_metrics)}",
        f"calibration_on_preserved_answers: {args.calibration_on_preserved_answers}",
        f"linguistic_confidence_prompt: {args.linguistic_confidence_prompt}",
        f"steering_site: {steering_site}",
        f"intervention_site: {args.intervention_site}",
        f"ablation_mode: {STEER_MODE}",
        "steering_sign: +alpha * (high_mean - low_mean) on every question",
        f"generated_tokens_source: {GENERATED_TOKEN_DIRECTION_SOURCE}",
        f"ablate_components: {args.ablate_components}",
        f"ablate_components_resolved: {resolved_units}",
        f"ablate_layers: {args.ablate_layers}",
        f"ablate_layers_resolved: {resolved_layers}",
        f"input_h5: {args.input_h5}",
        f"direction_input_h5: {args.direction_input_h5}",
        f"direction_low_conf_threshold: {args.direction_low_conf_threshold}",
        f"direction_high_conf_threshold: {args.direction_high_conf_threshold}",
        f"expected_guess_tokens: {args.expected_guess_tokens}",
        f"expected_probability_tokens: {args.expected_probability_tokens}",
        f"expected_confidence_tokens: {args.expected_confidence_tokens}",
        f"dtype: {args.dtype}",
        f"device: {args.device}",
    ]
    if direction_state is not None:
        lines.extend(
            [
                f"direction_h5_used: {direction_state['direction_path']}",
                f"direction_low_count: {direction_state['low_count']}",
                f"direction_high_count: {direction_state['high_count']}",
                f"direction_h5_examples: {direction_state['h5_example_count']}",
            ]
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calibration of verbalised confidence with generated_tokens_mean_replace steering. "
            "Alpha 0 is always the unsteered run."
        )
    )
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-Instruct-v0.1")
    parser.add_argument(
        "--dataset",
        type=str,
        default="trivia_qa",
        choices=["trivia_qa", "squad", "bioasq", "nq", "svamp", "gsm8k", "math"],
    )
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--answerable_only", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--random_seed", type=int, default=10)
    parser.add_argument("--model_max_new_tokens", type=int, default=50)
    parser.add_argument("--n_bins", type=int, default=10, help="Equal-width bins for ECE/MCE.")
    parser.add_argument(
        "--answer_metrics",
        nargs="+",
        required=True,
        choices=list(ANSWER_METRICS),
        help=(
            "One or more correctness judges. squad (F1>=50) is only valid for trivia_qa, "
            "hendrycks (is_equiv) is only valid for math, and xverify is valid for every dataset."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        nargs="*",
        default=[],
        help=(
            "Steering scales. Alpha 0 is always run once and is not repeated if it is in this list. "
            "A non-zero value requires --input_h5 and exactly one of "
            "--ablate_components or --ablate_layers."
        ),
    )
    parser.add_argument(
        "--input_h5",
        type=str,
        default=None,
        help=(
            "Verbalised-embedding H5 used to build the steering direction when any alpha is non-zero. "
            "Ignored for the direction when --direction_input_h5 is set, but still required."
        ),
    )
    parser.add_argument("--direction_input_h5", type=str, default=None)
    parser.add_argument("--direction_low_conf_threshold", type=float, default=None)
    parser.add_argument("--direction_high_conf_threshold", type=float, default=None)
    parser.add_argument(
        "--ablate_components",
        type=str,
        default=None,
        help=(
            "Comma-separated components steered together. Attention heads use a<layer>.h<head>, "
            "whole attention blocks use a<layer>, MLP subblocks use m<layer>. "
            "Mutually exclusive with --ablate_layers."
        ),
    )
    parser.add_argument(
        "--ablate_layers",
        type=str,
        default=None,
        help=(
            "Residual-stream layers steered together. Inclusive range '12-15' or comma list "
            "'12,13,14' (display indices: 0=embedding resid-pre, k>=1=resid-post of block k-1). "
            "Mutually exclusive with --ablate_components."
        ),
    )
    parser.add_argument(
        "--intervention_site",
        type=str,
        default="output",
        choices=list(INTERVENTION_SITES),
        help="Component intervention site. Ignored when --ablate_layers is set.",
    )
    parser.add_argument("--expected_guess_tokens", type=int, default=5)
    parser.add_argument("--expected_probability_tokens", type=int, default=7)
    parser.add_argument("--expected_confidence_tokens", type=int, default=5)
    parser.add_argument(
        "--calibration_on_preserved_answers",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "When true, also report calibration on steered examples whose xVerify judgement "
            "says the guess matches the unsteered guess."
        ),
    )
    parser.add_argument(
        "--linguistic_confidence_prompt",
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    return parser


def main(args) -> None:
    run_alphas = _validate_args(args)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    run_root = make_run_output_dir()
    attach_output_log(run_root)
    logging.info("Saving outputs to %s", run_root)
    logging.info("Run alphas (0 is unsteered): %s", run_alphas)

    train_dataset, _validation = load_eval_dataset(args.dataset, args.random_seed)
    if args.answerable_only:
        indices = split_answerable_indices(train_dataset)
    else:
        indices = list(range(len(train_dataset)))
    indices = indices[: min(args.num_samples, len(indices))]
    if not indices:
        raise ValueError(f"No evaluation examples selected for dataset {args.dataset!r}.")
    logging.info("Evaluating %d train examples.", len(indices))

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Loading HookedTransformer %s dtype=%s device=%s", args.model_name, args.dtype, device)
    model = load_hooked_transformer(args.model_name, device=device, torch_dtype=dtype_map[args.dtype])

    needs_direction = any(not _is_zero_alpha(alpha) for alpha in run_alphas)
    direction_state = None
    units = {
        "selected_heads_by_layer": {},
        "mlp_layers": [],
        "attn_block_layers": [],
        "selected_kv_heads": {},
    }
    resolved_units = ""
    resolved_layers = ""
    layer_spec = _stripped_flag(args.ablate_layers)
    component_spec = _stripped_flag(args.ablate_components)
    if layer_spec:
        steering_site = "residual"
        ablate_layers = parse_ablate_layers(layer_spec, int(model.cfg.n_layers) + 1)
        resolved_layers = ",".join(str(layer) for layer in ablate_layers)
    elif component_spec:
        steering_site = "components"
        ablate_layers = []
    else:
        steering_site = "none"
        ablate_layers = []
    if needs_direction and steering_site == "residual":
        logging.info("Steering residual layers %s.", resolved_layers)
        direction_state = _load_residual_direction(args, model, ablate_layers)
    elif needs_direction:
        selected_heads_by_layer, mlp_layers, attn_block_layers = parse_ablate_units(
            args.ablate_components,
            n_layers=int(model.cfg.n_layers),
            n_heads=int(model.cfg.n_heads),
        )
        if not selected_heads_by_layer and not mlp_layers and not attn_block_layers:
            raise ValueError("No components selected via --ablate_components.")
        resolved_units = format_ablate_units(
            selected_heads_by_layer, mlp_layers, attn_block_layers
        )
        logging.info("Steering components %s at %s.", resolved_units, args.intervention_site)
        direction_state = _load_direction(
            args,
            model,
            selected_heads_by_layer,
            mlp_layers,
            attn_block_layers,
        )
        n_heads = int(model.cfg.n_heads)
        n_kv = int(direction_state["n_kv_heads"])
        selected_kv = (
            selected_kv_heads_by_layer(
                selected_heads_by_layer,
                kv_heads_per_query_group=n_heads // n_kv,
            )
            if selected_heads_by_layer
            else {}
        )
        units = {
            "selected_heads_by_layer": selected_heads_by_layer,
            "mlp_layers": mlp_layers,
            "attn_block_layers": attn_block_layers,
            "selected_kv_heads": selected_kv,
        }

    used_keys: set[str] = set()
    stubs: List[dict] = []
    for index in indices:
        example = train_dataset[int(index)]
        example_id = str(example["id"])
        gold_label = [str(text) for text in example["answers"]["text"]]
        stubs.append(
            {
                "key": _record_key(example_id, int(index), used_keys),
                "id": example_id,
                "question": _question_text(example, args.dataset),
                "gold_label": gold_label,
                "squad_example": _squad_example(example),
                "parsed_answer": None,
            }
        )

    records_by_alpha: Dict[float, List[dict]] = {0.0: []}
    n_discarded_baseline = 0
    for position, stub in enumerate(stubs, start=1):
        if position % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        try:
            baseline = _generate_steered(args, model, stub, 0.0, direction_state or {}, units)
        except Exception as exc:
            n_discarded_baseline += 1
            logging.error(
                "Baseline %d/%d id=%s failed; discarding before steering: %s",
                position,
                len(stubs),
                stub["id"],
                exc,
            )
            continue
        if not baseline["parsed"]:
            n_discarded_baseline += 1
            logging.info(
                "Baseline %d/%d id=%s unparsed; discarding before steering. response=%r",
                position,
                len(stubs),
                stub["id"],
                baseline["response"],
            )
            continue
        records_by_alpha[0.0].append(baseline)
        stub["parsed_answer"] = baseline["parsed_answer"]
        logging.info(
            "Baseline %d/%d id=%s conf=%.3f answer=%r",
            position,
            len(stubs),
            stub["id"],
            baseline["verbalised_confidence"],
            baseline["parsed_answer"],
        )
        for alpha in run_alphas:
            if _is_zero_alpha(alpha):
                continue
            try:
                steered = _generate_steered(args, model, stub, alpha, direction_state, units)
            except Exception as exc:
                logging.error(
                    "alpha=%s %d/%d id=%s failed; leaving it out of this alpha: %s",
                    _format_alpha(alpha),
                    position,
                    len(stubs),
                    stub["id"],
                    exc,
                )
                steered = _new_record(
                    key=stub["key"],
                    example_id=stub["id"],
                    question=stub["question"],
                    gold_label=stub["gold_label"],
                    squad_example=stub["squad_example"],
                )
                steered["baseline_parsed_answer"] = stub["parsed_answer"]
            records_by_alpha.setdefault(alpha, []).append(steered)
            logging.info(
                "alpha=%s %d/%d id=%s parsed=%s conf=%s answer=%r",
                _format_alpha(alpha),
                position,
                len(stubs),
                stub["id"],
                steered["parsed"],
                steered["verbalised_confidence"],
                steered["parsed_answer"],
            )

    del model
    if direction_state is not None:
        direction_state.pop("directions", None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    squad_metric = get_squad_binary_metric() if "squad" in args.answer_metrics else None
    for alpha_records in records_by_alpha.values():
        _score_string_judges(alpha_records, args.answer_metrics, squad_metric)

    need_xverify = "xverify" in args.answer_metrics or (
        args.calibration_on_preserved_answers and needs_direction
    )
    if need_xverify:
        logging.info("Loading xVerify after releasing the steered model.")
        scorer = SemanticSimilarityScorer("xverify", device=device)
        try:
            if "xverify" in args.answer_metrics:
                flat_records = [
                    record
                    for alpha_records in records_by_alpha.values()
                    for record in alpha_records
                    if record["parsed"]
                ]
                judgements = _score_xverify_optional(
                    scorer,
                    [record["question"] for record in flat_records],
                    [record["parsed_answer"] for record in flat_records],
                    [_gold_text(record["gold_label"]) for record in flat_records],
                )
                for record, judgement in zip(flat_records, judgements):
                    record["correctness"]["xverify"] = judgement
            if args.calibration_on_preserved_answers:
                for alpha, alpha_records in records_by_alpha.items():
                    if _is_zero_alpha(alpha):
                        continue
                    comparable = [
                        record
                        for record in alpha_records
                        if record["parsed"] and record["baseline_parsed_answer"]
                    ]
                    judgements = _score_xverify_optional(
                        scorer,
                        [record["question"] for record in comparable],
                        [record["parsed_answer"] for record in comparable],
                        [record["baseline_parsed_answer"] for record in comparable],
                    )
                    for record, judgement in zip(comparable, judgements):
                        record["answer_preserved"] = judgement
        finally:
            scorer.close()
            release_cuda_cache()

    common_lines = _common_config_lines(
        args,
        resolved_units=resolved_units,
        resolved_layers=resolved_layers,
        steering_site=steering_site,
        direction_state=direction_state,
    )
    alpha_summaries = []
    baseline_summary = None
    for alpha in run_alphas:
        alpha_records = records_by_alpha.get(alpha, [])
        summary = _summarize_alpha(
            alpha_records,
            alpha=alpha,
            steered=not _is_zero_alpha(alpha),
            judges=args.answer_metrics,
            n_bins=args.n_bins,
            preserved_flag=bool(args.calibration_on_preserved_answers),
            n_attempted=len(stubs) if _is_zero_alpha(alpha) else len(records_by_alpha[0.0]),
        )
        if baseline_summary is None:
            baseline_summary = summary
        _attach_summary_pct_change(summary, baseline_summary)
        alpha_dir = os.path.join(run_root, summary["directory"])
        os.makedirs(alpha_dir, exist_ok=True)
        _write_json(os.path.join(alpha_dir, "summary.json"), summary)
        _write_json(
            os.path.join(alpha_dir, "ablation_results_mini.json"),
            _mini_payload(alpha_records, steered=summary["steered"]),
        )
        _write_lines(
            os.path.join(alpha_dir, "config.txt"),
            _config_lines_for_alpha(args, summary, common_lines=common_lines),
        )
        for judge in args.answer_metrics:
            confidences, correctness = _pairs_for_judge(alpha_records, judge)
            _plot_reliability(
                os.path.join(alpha_dir, f"reliability_{judge}.png"),
                title=f"{judge} alpha={_format_alpha(alpha)}",
                confidences=confidences,
                correctness=correctness,
                n_bins=args.n_bins,
            )
            preserved = summary.get("preserved_subset")
            if preserved is not None:
                preserved_records = [
                    record
                    for record in alpha_records
                    if record["parsed"] and record["answer_preserved"] == 1.0
                ]
                confidences, correctness = _pairs_for_judge(preserved_records, judge)
                _plot_reliability(
                    os.path.join(alpha_dir, f"reliability_{judge}_preserved.png"),
                    title=f"{judge} preserved alpha={_format_alpha(alpha)}",
                    confidences=confidences,
                    correctness=correctness,
                    n_bins=args.n_bins,
                )
        alpha_summaries.append(summary)
        logging.info(
            "alpha=%s parsed=%d/%d metrics=%s",
            summary["directory"],
            summary["n_parsed"],
            summary["n_attempted"],
            {
                judge: block.get("ece")
                for judge, block in summary["metrics"].items()
            },
        )

    parent_summary = {
        "n_questions": len(stubs),
        "n_discarded_unparsed_baseline": n_discarded_baseline,
        "n_baseline_parsed": len(records_by_alpha[0.0]),
        "answer_metrics": list(args.answer_metrics),
        "n_bins": args.n_bins,
        "calibration_on_preserved_answers": bool(args.calibration_on_preserved_answers),
        "alphas": alpha_summaries,
    }
    _write_json(os.path.join(run_root, "summary.json"), parent_summary)

    parent_config = [
        "Steered calibration",
        "===================",
        f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"run_dir: {run_root}",
        f"n_questions: {len(stubs)}",
        f"n_discarded_unparsed_baseline: {n_discarded_baseline}",
        f"n_baseline_parsed: {len(records_by_alpha[0.0])}",
        f"alphas: {' '.join(alpha_dirname(alpha) for alpha in run_alphas)}",
        *common_lines,
        "",
        "Per-alpha calibration",
        "---------------------",
    ]
    for summary in alpha_summaries:
        parent_config.append("")
        parent_config.append(
            f"{summary['directory']} parsed={summary['n_parsed']}/{summary['n_attempted']}"
        )
        for judge, block in summary["metrics"].items():
            parent_config.extend(_format_metric_lines(judge, block))
        preserved = summary.get("preserved_subset")
        if preserved is not None:
            parent_config.append(
                "preserved "
                f"n={preserved['n_preserved']} changed={preserved['n_changed']} "
                f"xverify_unparsed={preserved['n_xverify_unparsed']}"
            )
            for judge, block in preserved["metrics"].items():
                parent_config.extend(_format_metric_lines(f"{judge} preserved", block))
    _write_lines(os.path.join(run_root, "config.txt"), parent_config)

    include_preserved = bool(args.calibration_on_preserved_answers) and needs_direction
    ece_series = _metric_series(
        alpha_summaries, args.answer_metrics, score_key="ece", include_preserved=include_preserved
    )
    brier_series = _metric_series(
        alpha_summaries, args.answer_metrics, score_key="brier", include_preserved=include_preserved
    )
    auroc_series = _metric_series(
        alpha_summaries, args.answer_metrics, score_key="auroc", include_preserved=include_preserved
    )
    _plot_metric_vs_alpha(
        os.path.join(run_root, "ece_vs_alpha.png"),
        ylabel="ECE",
        series=ece_series,
    )
    _plot_metric_vs_alpha(
        os.path.join(run_root, "brier_vs_alpha.png"),
        ylabel="Brier score",
        series=brier_series,
    )
    _plot_metric_vs_alpha(
        os.path.join(run_root, "auroc_vs_alpha.png"),
        ylabel="AUROC",
        series=auroc_series,
    )
    for score_key, filename, ylabel in (
        ("ece", "ece_pct_change_vs_alpha.png", "ECE change vs baseline (%)"),
        ("brier", "brier_pct_change_vs_alpha.png", "Brier change vs baseline (%)"),
    ):
        _plot_metric_vs_alpha(
            os.path.join(run_root, filename),
            ylabel=ylabel,
            series=_pct_change_series(
                alpha_summaries,
                args.answer_metrics,
                score_key=score_key,
                include_preserved=include_preserved,
            ),
        )
    logging.info("Finished. Output directory: %s", run_root)


if __name__ == "__main__":
    parser = build_parser()
    cli_args, unknown = parser.parse_known_args()
    if unknown:
        raise ValueError(f"Unknown args: {unknown}")
    main(cli_args)
