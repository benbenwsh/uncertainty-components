"""Confidence-vs-alpha line plots for mass_mean_probe."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Sequence, Tuple, Union

import matplotlib.pyplot as plt

from plotting.paper_heatmaps import PAPER_DPI

_TICK_FS = 14
_LABEL_FS = 18
_LEGEND_FS = 14
_PAPER_FIGSIZE = (6.0, 3.5)
_TARGET_COLORS = {"high": "tab:blue", "low": "tab:orange"}
_TARGET_LEGEND = {"high": "high_to_low", "low": "low_to_high"}


def paper_no_legend_png_path(path: Union[str, Path]) -> Path:
    """``foo.png`` / ``foo_paper.png`` → ``foo_paper_no_legend.png`` (never the original)."""
    p = Path(path)
    if p.stem.endswith("_paper_no_legend"):
        return p
    if p.stem.endswith("_paper"):
        return p.with_name(f"{p.stem[: -len('_paper')]}_paper_no_legend{p.suffix}")
    return p.with_name(f"{p.stem}_paper_no_legend{p.suffix}")


def plot_mode_confidence_from_summary(
    *,
    mode_name: str,
    mode_payload: Dict[str, Dict[str, Dict[str, object]]],
    ablation_targets: Sequence[str],
    output_path: str,
    low_conf_threshold: float,
    high_conf_threshold: float,
) -> None:
    _plot_mode_confidence_from_summary(
        mode_name=mode_name,
        mode_payload=mode_payload,
        ablation_targets=ablation_targets,
        output_path=output_path,
        low_conf_threshold=low_conf_threshold,
        high_conf_threshold=high_conf_threshold,
        figsize=(12.0, 7.0),
        dpi=150,
        show_legend=True,
    )


def plot_mode_confidence_from_summary_paper(
    *,
    mode_name: str,
    mode_payload: Dict[str, Dict[str, Dict[str, object]]],
    ablation_targets: Sequence[str],
    output_path: str,
    low_conf_threshold: float,
    high_conf_threshold: float,
) -> None:
    """Compact paper figure with the legend; no title."""
    _plot_mode_confidence_from_summary(
        mode_name=mode_name,
        mode_payload=mode_payload,
        ablation_targets=ablation_targets,
        output_path=output_path,
        low_conf_threshold=low_conf_threshold,
        high_conf_threshold=high_conf_threshold,
        figsize=_PAPER_FIGSIZE,
        dpi=PAPER_DPI,
        show_legend=True,
    )


def plot_mode_confidence_from_summary_paper_no_legend(
    *,
    mode_name: str,
    mode_payload: Dict[str, Dict[str, Dict[str, object]]],
    ablation_targets: Sequence[str],
    output_path: str,
    low_conf_threshold: float,
    high_conf_threshold: float,
) -> None:
    """Paper figure without a legend."""
    _plot_mode_confidence_from_summary(
        mode_name=mode_name,
        mode_payload=mode_payload,
        ablation_targets=ablation_targets,
        output_path=output_path,
        low_conf_threshold=low_conf_threshold,
        high_conf_threshold=high_conf_threshold,
        figsize=_PAPER_FIGSIZE,
        dpi=PAPER_DPI,
        show_legend=False,
    )


def _plot_mode_confidence_from_summary(
    *,
    mode_name: str,
    mode_payload: Dict[str, Dict[str, Dict[str, object]]],
    ablation_targets: Sequence[str],
    output_path: str,
    low_conf_threshold: float,
    high_conf_threshold: float,
    figsize: Tuple[float, float],
    dpi: int,
    show_legend: bool,
) -> None:
    del mode_name
    fig, ax = plt.subplots(figsize=figsize)

    for target in ("high", "low"):
        if target not in ablation_targets:
            continue
        alpha_map = mode_payload.get(target, {})
        if not isinstance(alpha_map, dict):
            continue
        points: list[Tuple[float, float, int]] = []
        for metrics in alpha_map.values():
            if not isinstance(metrics, dict):
                continue
            mean_conf = metrics.get("mean_confidence")
            alpha_val = metrics.get("alpha_value")
            sample_count = metrics.get("sample_count", 0)
            if mean_conf is None or alpha_val is None:
                continue
            points.append((float(alpha_val), float(mean_conf), int(sample_count)))
        points.sort(key=lambda tup: tup[0])
        if points:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=1.8,
                color=_TARGET_COLORS[target],
                label=_TARGET_LEGEND[target],
            )
            for x_val, y_val, sample_count in points:
                ax.annotate(
                    str(sample_count),
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=_TICK_FS,
                    color=_TARGET_COLORS[target],
                )

    ax.axhline(
        y=float(high_conf_threshold),
        color=_TARGET_COLORS["high"],
        linestyle=":",
        linewidth=1.2,
        label="threshold_high",
    )
    ax.axhline(
        y=float(low_conf_threshold),
        color=_TARGET_COLORS["low"],
        linestyle=":",
        linewidth=1.2,
        label="threshold_low",
    )

    ax.set_xlabel("Alpha", fontsize=_LABEL_FS)
    ax.set_ylabel("Verbalised confidence", fontsize=_LABEL_FS)
    ax.tick_params(axis="both", labelsize=_TICK_FS)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(fontsize=_LEGEND_FS)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logging.info("Wrote %s", output_path)
