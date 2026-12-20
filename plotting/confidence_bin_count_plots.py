"""Histograms of verbalised-confidence bins from ``sample_bin_counts.txt``."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Tuple, Union

import matplotlib.pyplot as plt

from plotting.paper_heatmaps import PAPER_DPI, paper_png_path

_TICK_FS = 14
_LABEL_FS = 18
_PAPER_TICK_FS = 14
_PAPER_LABEL_FS = 18
_PAPER_FIGSIZE = (6.0, 3.5)

_TOTAL_RE = re.compile(r"^(\d+)\s+samples\s*$", re.IGNORECASE)
_BIN_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*:\s*(\d+)\s*$")


def paper_log_png_path(path: Union[str, Path]) -> Path:
    """``foo.png`` / ``foo_paper.png`` → ``foo_paper_log.png`` (never the original)."""
    p = Path(path)
    if p.stem.endswith("_paper_log"):
        return p
    if p.stem.endswith("_paper"):
        return p.with_name(f"{p.stem[: -len('_paper')]}_paper_log{p.suffix}")
    return p.with_name(f"{p.stem}_paper_log{p.suffix}")


def parse_sample_bin_counts_txt(path: Union[str, Path]) -> Tuple[int, Dict[float, int]]:
    """Parse ``sample_bin_counts.txt`` into ``(total_samples, {bin: count})``."""
    path = Path(path)
    total_samples: int | None = None
    bin_counts: Dict[float, int] = {}
    with open(path, encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            total_match = _TOTAL_RE.match(line)
            if total_match and total_samples is None and not bin_counts:
                total_samples = int(total_match.group(1))
                continue
            bin_match = _BIN_RE.match(line)
            if bin_match:
                bin_counts[float(bin_match.group(1))] = int(bin_match.group(2))
                continue
            raise ValueError(f"Unrecognized line {line_num} in {path}: {raw!r}")
    if total_samples is None:
        total_samples = sum(bin_counts.values())
    return total_samples, bin_counts


def _plot_bin_counts_histogram(
    *,
    bin_counts: Dict[float, int],
    output_path: Union[str, Path],
    figsize: Tuple[float, float],
    tick_fs: int,
    label_fs: int,
    dpi: int,
    pad_inches: float,
    log_y: bool = False,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bins_sorted = sorted(bin_counts)
    counts = [bin_counts[b] for b in bins_sorted]

    fig, ax = plt.subplots(figsize=figsize)
    if bins_sorted:
        width = 0.02 if len(bins_sorted) == 1 else min(
            0.02,
            0.8 * min(
                bins_sorted[i + 1] - bins_sorted[i] for i in range(len(bins_sorted) - 1)
            ),
        )
        ax.bar(bins_sorted, counts, width=width, align="center", color="tab:blue")
    ax.set_xlabel("Verbalised confidence", fontsize=label_fs)
    ax.set_ylabel("Count", fontsize=label_fs)
    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.set_xlim(-0.02, 1.02)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.3, which="both" if log_y else "major")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    logging.info("Wrote %s", output_path)


def plot_sample_bin_counts_histogram(
    *,
    bin_counts: Dict[float, int],
    output_path: Union[str, Path],
) -> None:
    """Standard (screen) histogram; no title."""
    _plot_bin_counts_histogram(
        bin_counts=bin_counts,
        output_path=output_path,
        figsize=(12.0, 7.0),
        tick_fs=_TICK_FS,
        label_fs=_LABEL_FS,
        dpi=150,
        pad_inches=0.1,
    )


def plot_sample_bin_counts_histogram_paper(
    *,
    bin_counts: Dict[float, int],
    output_path: Union[str, Path],
) -> None:
    """Compact paper histogram with large fonts relative to the figure; no title."""
    _plot_bin_counts_histogram(
        bin_counts=bin_counts,
        output_path=output_path,
        figsize=_PAPER_FIGSIZE,
        tick_fs=_PAPER_TICK_FS,
        label_fs=_PAPER_LABEL_FS,
        dpi=PAPER_DPI,
        pad_inches=0.08,
    )


def plot_sample_bin_counts_histogram_paper_log(
    *,
    bin_counts: Dict[float, int],
    output_path: Union[str, Path],
) -> None:
    """Paper histogram with log-scaled y-axis; no title."""
    _plot_bin_counts_histogram(
        bin_counts=bin_counts,
        output_path=output_path,
        figsize=_PAPER_FIGSIZE,
        tick_fs=_PAPER_TICK_FS,
        label_fs=_PAPER_LABEL_FS,
        dpi=PAPER_DPI,
        pad_inches=0.08,
        log_y=True,
    )


def plot_histograms_from_sample_bin_counts_txt(
    path: Union[str, Path],
    *,
    histogram_path: Union[str, Path] | None = None,
    paper_path: Union[str, Path] | None = None,
    paper_log_path: Union[str, Path] | None = None,
) -> Tuple[Path, Path, Path]:
    """Read ``sample_bin_counts.txt`` and write standard, paper, and paper-log histograms."""
    path = Path(path)
    _total, bin_counts = parse_sample_bin_counts_txt(path)
    hist_path = Path(histogram_path) if histogram_path is not None else path.with_name(
        f"{path.stem}_histogram.png"
    )
    paper_out = Path(paper_path) if paper_path is not None else paper_png_path(hist_path)
    paper_log_out = (
        Path(paper_log_path)
        if paper_log_path is not None
        else paper_log_png_path(hist_path)
    )
    plot_sample_bin_counts_histogram(bin_counts=bin_counts, output_path=hist_path)
    plot_sample_bin_counts_histogram_paper(bin_counts=bin_counts, output_path=paper_out)
    plot_sample_bin_counts_histogram_paper_log(
        bin_counts=bin_counts, output_path=paper_log_out
    )
    return hist_path, paper_out, paper_log_out
