from __future__ import annotations

import json
import logging
import subprocess
import sys
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import List, Optional

import typer
from typer.core import TyperGroup

from .benchmark import format_benchmark_markdown, format_benchmark_table, summarize_benchmark_dir
from .inspect_utils import format_run_inspection, summarize_run_dir
from .logging_utils import setup_logging
from .pipeline import run_pipeline
from .report_html import generate_html_report
from .types import RunArgs


class UCGenGroup(TyperGroup):
    """Keep the original single-command option-only invocation working."""

    def parse_args(self, ctx, args):
        if args and args[0].startswith("--") and args[0] != "--help":
            args = ["run", *args]
        return super().parse_args(ctx, args)


app = typer.Typer(cls=UCGenGroup, add_completion=False, help="交互式 UML 用例图自动生成系统（ucgen）")


BACKENDS = "mock/openai/deepseek/qwen/doubao/gemini/grok/multi"


@app.command("run", help=f"Generate a use case diagram. Backends: {BACKENDS}")
def run(
    req: Path = typer.Option(
        ..., "--req", exists=True, file_okay=True, dir_okay=False, help="需求文本文件路径"
    ),
    out: Path = typer.Option(Path("out"), "--out", help="输出目录"),
    max_iters: int = typer.Option(4, "--max-iters", min=1, max=10, help="最大迭代轮次（默认 4）"),
    backend: str = typer.Option("mock", "--backend", help="后端：" + BACKENDS.replace("/", " / ")),
    temperature: float = typer.Option(
        0.9, "--temperature", min=0.0, max=2.0, help="采样温度（建议 0.7~1.0）"
    ),
    n_samples: int = typer.Option(6, "--n-samples", min=1, max=20, help="每模型采样次数（建议 5~10）"),
    models: List[str] = typer.Option([], "--models", help="multi 模式下模型列表（可多次传入）"),
    seed: int = typer.Option(7, "--seed", help="随机种子"),
    interactive: bool = typer.Option(True, "--interactive/--no-interactive", help="是否进行交互式澄清"),
    jaccard_threshold: float = typer.Option(0.98, "--jaccard-threshold", min=0.0, max=1.0, help="收敛阈值"),
    render: str = typer.Option("auto", "--render", help="渲染：auto/off/png/svg"),
    config: Optional[Path] = typer.Option(
        None, "--config", exists=True, file_okay=True, dir_okay=False, help="可选 config.yaml"
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="日志级别：DEBUG/INFO/WARNING/ERROR"),
):
    setup_logging(level=log_level)
    logging.getLogger("ucgen").info("Starting ucgen run...")

    args = RunArgs(
        req_path=req,
        out_dir=out,
        max_iters=max_iters,
        backend=backend,
        temperature=temperature,
        n_samples=n_samples,
        models=models,
        seed=seed,
        interactive=interactive,
        jaccard_threshold=jaccard_threshold,
        render=render,
        config_path=config,
    )
    run_pipeline(args)


@app.command("ui")
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address. Use a trusted network only."),
    port: int = typer.Option(8501, "--port", min=1, max=65535),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser on startup."),
):
    """Launch the Streamlit workbench for saved runs and live pipelines."""
    if find_spec("streamlit") is None:
        typer.echo('Streamlit is missing. Install the workbench with pip install -e ".[ui]"', err=True)
        raise typer.Exit(code=1)
    script = Path(__file__).parent / "ui" / "app.py"
    status = subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(script),
        f"--server.address={host}", f"--server.port={port}",
        f"--server.headless={str(no_browser).lower()}", "--browser.gatherUsageStats=false",
    ])
    raise typer.Exit(code=status)


@app.command("inspect")
def inspect_run(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON with iteration details."),
    verbose: bool = typer.Option(False, "--verbose", help="Show graph elements, conflicts and evidence."),
):
    """Inspect one saved run or iteration."""
    try:
        if as_json:
            typer.echo(json.dumps(summarize_run_dir(run_dir), ensure_ascii=False, indent=2))
        else:
            typer.echo(format_run_inspection(run_dir, verbose))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN_DIR") from exc


@app.command("report")
def report(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    out: Optional[Path] = typer.Option(None, "--out", dir_okay=False, help="Destination HTML file."),
):
    """Build a standalone interactive HTML report from a saved run."""
    try:
        typer.echo(str(generate_html_report(run_dir, out)))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


class BenchmarkFormat(str, Enum):
    table = "table"
    markdown = "markdown"
    json = "json"


@app.command("benchmark")
def benchmark(
    bench_dir: Path = typer.Option(Path("benchmarks/experiment_01"), "--dir", exists=True, file_okay=False),
    output_format: BenchmarkFormat = typer.Option(BenchmarkFormat.table, "--format"),
    out: Optional[Path] = typer.Option(None, "--out", dir_okay=False, help="Write UTF-8 output to a file."),
):
    """Summarize one saved run or a directory of runs."""
    try:
        summary = summarize_benchmark_dir(bench_dir)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--dir") from exc

    if output_format == BenchmarkFormat.json:
        result = json.dumps(summary, ensure_ascii=False, indent=2)
    elif output_format == BenchmarkFormat.markdown:
        result = format_benchmark_markdown(summary)
    else:
        result = format_benchmark_table(summary)
    if out is None:
        typer.echo(result)
    else:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(result + "\n", encoding="utf-8")
        except OSError as exc:
            raise typer.BadParameter(str(exc), param_hint="--out") from exc


if __name__ == "__main__":
    app()
