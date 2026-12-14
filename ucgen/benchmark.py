"""Aggregate saved UCGen runs. Rates are fractions and counts include all iterations."""

from __future__ import annotations

from pathlib import Path

from .inspect_utils import summarize_run_dir


def summarize_benchmark_dir(bench_dir: Path) -> dict:
    """Accept one run or a tree of runs, in deterministic path order."""
    root = Path(bench_dir)
    reports = (
        [root / "report.json"] if (root / "report.json").is_file() else sorted(root.rglob("report.json"))
    )
    if not reports:
        raise ValueError(f"No report.json found in {root}")
    runs = []
    for report in reports:
        run = summarize_run_dir(report.parent)
        del run["iteration_details"]
        runs.append(run)

    candidates = sum(r["total_candidates"] for r in runs)
    parsed = sum(r["parsed_ok"] for r in runs)
    aggregate = {
        "total_runs": len(runs),
        "converged_runs": sum(r["converged"] for r in runs),
        "total_candidates": candidates,
        "total_parsed_ok": parsed,
        "overall_parse_rate": parsed / candidates if candidates else 0.0,
        "min_iters": min(r["iterations"] for r in runs),
        "max_iters": max(r["iterations"] for r in runs),
        "total_validated_elements": sum(sum(r["validated_three_state"]["total"].values()) for r in runs),
    }
    return {"runs": runs, "aggregate": aggregate}


def _rows(summary: dict) -> list[list[str]]:
    rows = [
        [
            "Run",
            "Backend",
            "Iters",
            "Parsed",
            "Rate",
            "Stop",
            "Jaccard",
            "A/U/R",
            "Conflicts",
            "Questions",
            "Accept/Reject/Unknown",
            "LP",
        ]
    ]
    for run in summary["runs"]:
        score = run["final_jaccard"]
        states = run["validated_three_state"]["total"]
        rows.append(
            [
                run["run_name"],
                run["backend"],
                str(run["iterations"]),
                f"{run['parsed_ok']}/{run['total_candidates']}",
                f"{run['parse_rate']:.2%}",
                run["stop_reason"],
                "-" if score is None else f"{score:.4f}",
                f"{run['final_actors']}/{run['final_usecases']}/{run['final_relations']}",
                str(run["total_conflicts"]),
                str(run["total_questions"]),
                f"{states['accept']}/{states['reject']}/{states['unknown']}",
                str(run["asp_lp_files"]["count"]),
            ]
        )
    return rows


def _caption(summary: dict) -> str:
    stats = summary["aggregate"]
    return (
        f"Converged {stats['converged_runs']}/{stats['total_runs']} runs. "
        f"Parsed {stats['total_parsed_ok']}/{stats['total_candidates']} ({stats['overall_parse_rate']:.2%}). "
        f"Iterations per run {stats['min_iters']}-{stats['max_iters']}. "
        f"Validated {stats['total_validated_elements']} elements across all iterations."
    )


_LEGEND = "A/U/R = final actors/use cases/relations. Conflicts count merge conflicts. LP = ASP program files."


def format_benchmark_markdown(summary: dict) -> str:
    rows = _rows(summary)
    rows.insert(1, ["---"] * len(rows[0]))
    table = "\n".join("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows)
    return f"# UCGen benchmark\n\n{_caption(summary)}\n\n{table}\n\n{_LEGEND}"


def format_benchmark_table(summary: dict) -> str:
    rows = _rows(summary)
    widths = [max(map(len, column)) for column in zip(*rows)]
    rows.insert(1, ["-" * width for width in widths])
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    return "\n".join([*lines, "", _caption(summary), _LEGEND])
