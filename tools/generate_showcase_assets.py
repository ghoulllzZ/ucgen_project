"""Run from the checkout with python -m tools.generate_showcase_assets.

Requires matplotlib, Pillow and a Chromium browser (or set EDGE_PATH).
The report is rendered from a local file. No server or API key is needed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from ucgen.benchmark import summarize_benchmark_dir
from ucgen.inspect_utils import DECISIONS
from ucgen.report_html import generate_html_report
from ucgen.svg_render import render_puml_file_to_svg

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "benchmarks" / "experiment_01"
ASSETS = ROOT / "docs" / "assets"
MODELS = {"deepseek": "DeepSeek", "openai": "OpenAI", "qwen": "Qwen"}
INK, MUTED = "#172E48", "#49617B"


def plot_experiment(path: Path) -> None:
    summary = summarize_benchmark_dir(EXPERIMENT)
    stats = summary["aggregate"]
    runs = summary["runs"]
    names = [MODELS[r["backend"]] for r in runs]
    fig, (lines, bars) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.973, top=0.68, bottom=0.15, wspace=0.24)
    fig.text(0.037, 0.90, "Experiment 01   /   Model comparison", weight="bold", color=INK, size=18)
    badge = (
        f"{stats['overall_parse_rate']:.0%} Parse Rate "
        f"({stats['total_parsed_ok']}/{stats['total_candidates']})"
    )
    fig.text(
        0.959,
        0.91,
        badge,
        ha="right",
        size=11,
        color="#056455",
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.55", fc="#E0F6EF", ec="none"),
    )

    for ax, title in [(lines, "Jaccard similarity"), (bars, "Three-state validation")]:
        ax.set_title(title, loc="left", pad=43, weight="bold", size=13, color=INK)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE6EF", linewidth=0.8)
        ax.tick_params(length=0, pad=8, labelcolor=MUTED)
    for run, name, color, marker in zip(runs, names, ["#2850B7", "#008875", "#AC4B91"], "os^"):
        scores = run["jaccard_history"]
        lines.plot(
            range(1, len(scores) + 1),
            scores,
            label=name,
            color=color,
            lw=2.5,
            marker=marker,
            markersize=7,
            markeredgecolor="white",
            zorder=3,
            alpha=0.9,
        )
    lines.axhline(0.98, ls="--", color=MUTED, lw=1.4, label="Threshold 0.98")
    lines.set(xticks=range(1, stats["max_iters"] + 1), ylim=(-0.05, 1.07))
    lines.set_xlabel("Iteration", labelpad=9, color=MUTED)
    for offset, state, color in zip((-0.25, 0, 0.25), DECISIONS, ["#087F78", "#CC5849", "#E2A029"]):
        counts = [r["validated_three_state"]["total"][state] for r in runs]
        group = bars.bar(
            [i + offset for i in range(len(runs))], counts, 0.215, color=color, label=state.title()
        )
        bars.bar_label(group, padding=4, color=INK, size=10, weight="bold")
    bars.set_xticks(range(len(names)), names)
    bars.margins(y=0.14)
    bars.set_xlabel("Element decisions across all iterations", labelpad=9, color=MUTED)
    for ax in (lines, bars):
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.045),
            ncol=4,
            frameon=False,
            fontsize=9,
            borderaxespad=0,
            handlelength=1.7,
            columnspacing=1.45,
            labelcolor=INK,
        )
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def capture_report(path: Path) -> None:
    width, height = 1440, 1080
    browser = os.getenv("EDGE_PATH") or next(
        (exe for name in ("msedge", "chromium", "google-chrome") if (exe := shutil.which(name))),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    )
    with TemporaryDirectory(dir=ASSETS, ignore_cleanup_errors=True) as temp:
        scratch = Path(temp)
        report = generate_html_report(EXPERIMENT / "out_qwen", scratch / "report.html")
        screenshot = scratch / "preview.png"
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={scratch / 'profile'}",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                "--disable-background-mode",
                "--hide-scrollbars",
                f"--screenshot={screenshot}",
                report.as_uri(),
            ],
            check=True,
            timeout=60,
        )
        with Image.open(screenshot) as img:
            if img.size != (width, height) or img.convert("L").getextrema()[0] > 120:
                raise ValueError("Unexpected report screenshot size or blank page")
        screenshot.replace(path)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for backend in ("qwen", "deepseek"):
        render_puml_file_to_svg(
            EXPERIMENT / f"out_{backend}" / "final_usecase.puml",
            ASSETS / f"uml_experiment01_{backend}.svg",
            title=f"Experiment 01 — {MODELS[backend]} Final Use Case Diagram",
        )
    plot_experiment(ASSETS / "benchmark_convergence.png")
    capture_report(ASSETS / "report_preview.png")


if __name__ == "__main__":
    main()
