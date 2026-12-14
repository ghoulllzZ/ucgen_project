"""Read-only projections of saved UCGen runs. No UI dependencies."""

from __future__ import annotations

import json
from pathlib import Path

from ucgen.inspect_utils import DECISIONS, _read, summarize_run_dir

def _find_project_root() -> Path:
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "benchmarks").is_dir():
        return pkg_root
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        if (base / "benchmarks").is_dir():
            return base
    return pkg_root


PROJECT = _find_project_root()
BENCHMARKS = PROJECT / "benchmarks"
EXPERIMENT = BENCHMARKS / "experiment_01"
MODEL_NAMES = {"deepseek": "DeepSeek", "openai": "OpenAI", "qwen": "Qwen"}


def discover_runs(root: Path = BENCHMARKS) -> dict[str, Path]:
    """Use relative labels to disambiguate runs with the same directory name."""
    return {
        path.parent.relative_to(root).as_posix(): path.parent
        for path in sorted(root.rglob("report.json"))
        if path.is_file()
    }


def load_run(root: Path) -> dict:
    run = summarize_run_dir(root)
    args = _read(root / "report.json", {}).get("args", {})
    run["threshold"] = float(args.get("jaccard_threshold", 0.98))
    return run


def iteration_rows(run: dict) -> list[dict]:
    return [
        {
            "Iteration": row["iteration"],
            "Parsed": f"{row['parsed_ok']}/{row['total_candidates']}",
            "Jaccard": row["jaccard"],
            "Merge conflicts": row["total_conflicts"],
            "Questions": row["total_questions"],
            **{
                key.title(): sum(map(len, (row["validated"] or {}).get(key, {}).values()))
                for key in DECISIONS
            },
        }
        for row in run["iteration_details"]
    ]


def _text(value) -> str:
    return " · ".join(map(str, value)) if isinstance(value, list) else str(value)


def validation_rows(row: dict, decision: str = "all", category: str = "all") -> list[dict]:
    """Flatten one iteration, keeping sources separate from other evidence."""
    result = []
    for state, groups in (row["validated"] or {}).items():
        if decision not in ("all", state):
            continue
        for kind, items in groups.items():
            if category not in ("all", kind):
                continue
            for item in items:
                label = item.get("name") or f"{item.get('src')} → {item.get('dst')} ({item.get('kind')})"
                evidence = dict(item.get("evidence") or {})
                sources = evidence.pop("sources", item.get("sources", []))
                result.append(
                    {
                        "Element": label,
                        "Category": kind,
                        "Decision": state,
                        "Reasons": _text(item.get("reasons", [])),
                        "Evidence": json.dumps(evidence, ensure_ascii=False),
                        "Sources": _text(sources),
                    }
                )
    return result


def comparison_rows(summary: dict) -> list[dict]:
    return [
        {
            "Backend": MODEL_NAMES.get(run["backend"], run["backend"]),
            "Iterations": run["iterations"],
            "Parsed": f"{run['parsed_ok']}/{run['total_candidates']}",
            "Parse rate": f"{run['parse_rate']:.1%}",
            "Converged": run["converged"],
            "Final Jaccard": run["final_jaccard"],
            **{k.title(): v for k, v in run["validated_three_state"]["total"].items()},
        }
        for run in summary["runs"]
    ]
