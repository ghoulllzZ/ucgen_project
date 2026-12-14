import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ucgen.benchmark import format_benchmark_markdown, format_benchmark_table, summarize_benchmark_dir
from ucgen.cli import app
from ucgen.config import load_config
from ucgen.inspect_utils import format_run_inspection, summarize_run_dir
from ucgen.pipeline import get_llms

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"


def test_experiment_metrics():
    summary = summarize_benchmark_dir(BENCHMARKS / "experiment_01")
    assert summary["aggregate"] == {
        "total_runs": 3,
        "converged_runs": 3,
        "total_candidates": 72,
        "total_parsed_ok": 72,
        "overall_parse_rate": 1.0,
        "min_iters": 3,
        "max_iters": 5,
        "total_validated_elements": 232,
    }
    assert [
        (r["backend"], r["iterations"], r["total_conflicts"], r["total_questions"]) for r in summary["runs"]
    ] == [("deepseek", 5, 17, 18), ("openai", 3, 13, 13), ("qwen", 4, 16, 17)]
    assert all(r["final_jaccard"] == 1.0 for r in summary["runs"])
    assert "72/72" in format_benchmark_table(summary)
    assert "| out_deepseek |" in format_benchmark_markdown(summary)


def test_showcase_and_weighted_rate():
    summary = summarize_benchmark_dir(BENCHMARKS / "asp_showcase")
    (run,) = summary["runs"]
    assert summary["aggregate"]["total_validated_elements"] == 176
    assert run["parsed_ok"] == 11
    assert run["parse_rate"] == 11 / 18
    assert run["jaccard_history"] == [0.0, 11 / 59, 0.3]
    assert not run["converged"] and run["stop_reason"] == "max_iters"
    assert (run["final_actors"], run["final_usecases"], run["final_relations"]) == (1, 9, 14)
    assert (run["total_conflicts"], run["total_questions"]) == (7, 42)
    assert run["validated_three_state"]["total"] == {"accept": 135, "reject": 7, "unknown": 34}
    assert run["validated_three_state"]["usecases"] == {"accept": 24, "reject": 1, "unknown": 27}
    assert run["asp_lp_files"]["count"] == 4
    assert "iter_1/asp/asp_prune.lp" in run["asp_lp_files"]["paths"]
    assert summarize_benchmark_dir(BENCHMARKS)["aggregate"]["overall_parse_rate"] == 83 / 90


def test_partial_run_and_legacy_iteration(tmp_path):
    folder = tmp_path / "iter_10"
    (folder / "candidates").mkdir(parents=True)
    (folder / "candidates" / "one.puml").write_text('@startuml\nactor "User"\n@enduml', encoding="utf-8")
    (folder / "conflicts.json").write_text('{"conflicts":[{"conflict_type":"missing_condition"}]}')
    (folder / "merged_graph.json").write_text('{"nodes":[{"name":"User","status":"common"}]}')
    (tmp_path / "iter_2").mkdir()
    run = summarize_run_dir(tmp_path)
    assert [item["iteration"] for item in run["iteration_details"]] == ["iter_2", "iter_10"]
    assert run["parsed_ok"] == run["total_candidates"] == 1
    assert run["final_jaccard"] is None
    text = format_run_inspection(folder, verbose=True)
    assert "Validation unavailable" in text
    assert "common nodes: User" in text
    assert "fuzzy conflict: missing_condition" in text


def test_report_only_and_empty_edge_sets(tmp_path):
    row = {"rule_report": {"kept_edges": []}, "candidates": [{"parse_error": "invalid"}]}
    (tmp_path / "report.json").write_text(json.dumps({"iterations": [row, row]}))
    run = summarize_run_dir(tmp_path)
    assert run["jaccard_history"] == [0.0, 1.0]
    assert run["total_candidates"] == 2 and run["parsed_ok"] == 0


def test_cli_json_and_file_output(tmp_path):
    runner = CliRunner()
    folder = str(BENCHMARKS / "asp_showcase")
    result = runner.invoke(app, ["inspect", folder, "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["iteration_details"][0]["parsed_ok"] == 4
    target = tmp_path / "nested" / "report.md"
    result = runner.invoke(app, ["benchmark", "--dir", folder, "--format", "markdown", "--out", str(target)])
    assert result.exit_code == 0
    assert "11/18" in target.read_text(encoding="utf-8")
    assert runner.invoke(app, ["benchmark", "--dir", str(tmp_path)]).exit_code == 2
    assert runner.invoke(app, ["benchmark", "--format", "csv"]).exit_code == 2


@pytest.mark.parametrize("backend,prefix", [("doubao", "ARK"), ("grok", "XAI")])
def test_configured_single_backend(monkeypatch, backend, prefix):
    monkeypatch.setenv(f"{prefix}_API_KEY", "test")
    monkeypatch.setenv(f"{prefix}_MODEL", "test-model")
    config = load_config(ROOT / "config.yaml.example")
    (adapter,) = get_llms(backend, [], config)
    assert (adapter.name, adapter.api_key, adapter.model) == (backend, "test", "test-model")


def test_option_only_compatibility(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr("ucgen.cli.run_pipeline", captured.append)
    result = CliRunner().invoke(
        app,
        [
            "--req",
            str(ROOT / "examples" / "req_warehouse.txt"),
            "--out",
            str(tmp_path),
            "--no-interactive",
            "--models",
            "qwen",
            "--models",
            "grok",
            "--backend",
            "multi",
        ],
    )
    assert result.exit_code == 0
    (args,) = captured
    assert args.models == ["qwen", "grok"] and not args.interactive
