import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ucgen import cli
from ucgen.benchmark import summarize_benchmark_dir
from ucgen.inspect_utils import clarification_trace
from ucgen.ui.data import (
    EXPERIMENT,
    PROJECT,
    comparison_rows,
    discover_runs,
    iteration_rows,
    load_run,
    validation_rows,
)
from ucgen.ui.runner import run_live


def test_ui_help():
    result = CliRunner().invoke(cli.app, ["ui", "--help"])
    assert result.exit_code == 0
    assert "8501" in result.output and "127.0.0.1" in result.output


def test_missing_streamlit(monkeypatch):
    monkeypatch.setattr(cli, "find_spec", lambda name: None)
    result = CliRunner().invoke(cli.app, ["ui"])
    assert result.exit_code == 1
    assert 'pip install -e ".[ui]"' in result.output


def test_ui_launch_options(monkeypatch):
    command = []
    monkeypatch.setattr(cli, "find_spec", lambda name: True)
    monkeypatch.setattr(cli.subprocess, "call", lambda args: command.extend(args) or 0)
    result = CliRunner().invoke(cli.app, ["ui", "--host", "localhost", "--port", "8765", "--no-browser"])
    assert result.exit_code == 0
    assert Path(command[4]).is_file()
    assert {"--server.address=localhost", "--server.port=8765", "--server.headless=true"} <= set(command)


def test_benchmark_data():
    runs = discover_runs()
    assert {
        "asp_showcase",
        *(f"experiment_01/out_{m}" for m in ("deepseek", "openai", "qwen")),
    } <= runs.keys()
    summary = summarize_benchmark_dir(EXPERIMENT)
    rows = comparison_rows(summary)
    assert [row["Iterations"] for row in rows] == [5, 3, 4]
    assert [row["Parsed"] for row in rows] == ["30/30", "18/18", "24/24"]
    assert [row["Accept"] for row in rows] == [75, 41, 62]
    run = load_run(runs["experiment_01/out_qwen"])
    assert run["threshold"] == 0.98
    assert [row["Jaccard"] for row in iteration_rows(run)] == run["jaccard_history"]
    trace, constraints = clarification_trace(runs["experiment_01/out_qwen"], run["iteration_details"])
    assert trace[0]["conflicts"] and trace[0]["questions"][0]["id"] in trace[0]["answers"]
    assert "must_include" in constraints


def test_asp_evidence_and_filters():
    root = discover_runs()["asp_showcase"]
    run = load_run(root)
    assert run["asp_lp_files"]["count"] == 4
    assert all((root / p).read_text(encoding="utf-8") for p in run["asp_lp_files"]["paths"])
    first = run["iteration_details"][0]
    before = validation_rows(first)
    (actor,) = validation_rows(first, "accept", "actors")
    assert actor["Reasons"] and "freq" in actor["Evidence"] and "it1_qwen" in actor["Sources"]
    assert validation_rows(first, "reject", "actors") == []
    assert validation_rows(first) == before


def test_live_mock_run(tmp_path, monkeypatch):
    monkeypatch.setenv("UCGEN_ASP_DUMP_DIR", "previous")
    count = run_live(
        tmp_path,
        "用户可以创建和移动图形。",
        backend="mock",
        models=[],
        max_iters=1,
        n_samples=2,
        temperature=0.5,
        seed=42,
        jaccard_threshold=0.75,
    )
    assert count == 0 and os.environ["UCGEN_ASP_DUMP_DIR"] == "previous"
    run = load_run(tmp_path / "run")
    assert run["threshold"] == 0.75 and run["parsed_ok"] == 2
    assert (tmp_path / "run" / "final_usecase.puml").is_file()


def test_streamlit_workbench():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT / "ucgen" / "ui" / "app.py"), default_timeout=45).run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 4 and len(app.get("download_button")) == 3
    app.sidebar.selectbox[0].select("asp_showcase").run()
    assert not app.exception and not app.error
    assert any("asp_extend.lp" in box.value for box in app.selectbox)
    app.sidebar.radio[0].set_value("Live 7-Stage Pipeline Runner").run()
    assert not app.exception and not app.error
    app.sidebar.slider[0].set_value(1)
    app.sidebar.slider[1].set_value(2)
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 4 and len(app.get("download_button")) == 3
    app.run()
    assert not app.exception and not app.error and len(app.tabs) == 4
