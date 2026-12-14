"""Read saved runs without invoking an LLM, renderer or solver."""

from __future__ import annotations

import json
from pathlib import Path

from .merge import jaccard_similarity_edges
from .plantuml import parse_plantuml_usecase_diagram
from .types import PlantUMLParseError

CATEGORIES = ("actors", "usecases", "relations")
DECISIONS = ("accept", "reject", "unknown")


def _read(path: Path, default=None):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _records(value) -> list[dict]:
    """Allow lists and older name-keyed collections."""
    if isinstance(value, dict):
        value = list(value.values())
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _iterations(root: Path, report: dict) -> list[tuple[Path, dict]]:
    # A completed run can share its directory with stale iterations from a longer run.
    rows = _records(report.get("iterations"))
    if rows:
        return [(root / f"iter_{int(row.get('iter_index', i))}", row) for i, row in enumerate(rows, 1)]
    dirs = [p for p in root.glob("iter_*") if p.is_dir() and p.name[5:].isdigit()]
    if dirs:
        return [(p, {}) for p in sorted(dirs, key=lambda p: int(p.name[5:]))]
    if any(
        (root / name).exists()
        for name in ("merged_graph.json", "validated.json", "conflicts.json", "questions.json", "candidates")
    ):
        return [(root, {})]
    if not report:
        raise ValueError(f"No run artifacts found in {root}")
    return []


def _candidate_counts(folder: Path, row: dict) -> tuple[int, int]:
    # Verify the saved diagrams directly, falling back to report-only archives.
    files = list((folder / "candidates").glob("*.puml"))
    candidates = _records(row.get("candidates"))
    if not files:
        return len(candidates), sum(not item.get("parse_error") for item in candidates)
    ok = 0
    for file in files:
        try:
            parse_plantuml_usecase_diagram(file.read_text(encoding="utf-8-sig"))
        except (PlantUMLParseError, ValueError):
            continue
        ok += 1
    # Missing files can still have parse results in a partially archived report.
    saved = {file.stem for file in files}
    missing = [c for c in candidates if c.get("candidate_id") and c["candidate_id"] not in saved]
    return len(files) + len(missing), ok + sum(not c.get("parse_error") for c in missing)


def _validation(data: dict) -> dict:
    groups = {key: {cat: [] for cat in CATEGORIES} for key in (*DECISIONS, "other")}
    for category in CATEGORIES:
        for item in _records(data.get(category)):
            decision = str(item.get("decision", "")).lower()
            groups.get(decision, groups["other"])[category].append(item)
    return groups


def _classify_graph(graph: dict) -> dict:
    groups = {key: {"nodes": [], "edges": []} for key in ("common", "conflict", "unknown", "other")}
    for kind in ("nodes", "edges"):
        for item in _records(graph.get(kind)):
            status = str(item.get("status", "")).lower()
            groups.get(status, groups["other"])[kind].append(item)
    return groups


def _split_conflicts(items: list[dict]) -> dict:
    groups = {"strict": [], "fuzzy": []}
    for item in items:
        kind = str(item.get("conflict_type", "")).lower()
        fuzzy = kind.endswith("_uncertain") or "missing" in kind or "unknown" in kind
        groups["fuzzy" if fuzzy else "strict"].append(item)
    return groups


def _final_counts(root: Path, final: dict, graph: dict) -> tuple[int, int, int]:
    # Stored absolute/relative paths may refer to the original author's machine.
    path = root / "final_usecase.puml"
    if path.is_file():
        try:
            diagram = parse_plantuml_usecase_diagram(path.read_text(encoding="utf-8-sig"))
        except (PlantUMLParseError, ValueError):
            pass
        else:
            return len(diagram.actors), len(diagram.usecases), len(diagram.relations)
    names = final.get("nodes") or []
    nodes = [n for n in _records(graph.get("nodes")) if n.get("name") in names]
    actors = sum(n.get("node_type") == "actor" for n in nodes)
    usecases = sum(n.get("node_type") == "usecase" for n in nodes)
    if "actors" in final:
        actors = len(final["actors"] or [])
    if "usecases" in final:
        usecases = len(final["usecases"] or [])
    return actors, usecases, len(final.get("edges", final.get("relations")) or [])


def summarize_run_dir(run_dir: Path) -> dict:
    """Return JSON-safe totals and per-iteration evidence, including for an isolated iter_N.

    Count merge conflicts from conflicts.json. The report's unresolved list also
    includes validator issues, so it is only a fallback for legacy runs.
    """
    root = Path(run_dir)
    report = _mapping(_read(root / "report.json"))
    args = _mapping(report.get("args"))
    rounds = _iterations(root, report)
    details = []
    totals = {cat: dict.fromkeys(DECISIONS, 0) for cat in (*CATEGORIES, "total")}
    history = []
    previous = None
    lp_paths = []
    graph = {}
    for folder, row in rounds:
        graph = _mapping(_read(folder / "merged_graph.json"))
        candidates, parsed = _candidate_counts(folder, row)
        conflicts = _read(folder / "conflicts.json", row.get("conflicts"))
        conflicts = _records(_mapping(conflicts).get("conflicts", conflicts))
        questions = _read(folder / "questions.json", row.get("questions")) or []
        questions = _mapping(questions).get("questions", questions)
        if not isinstance(questions, (list, dict)):
            questions = []
        validated = _read(folder / "validated.json", row.get("validated"))
        groups = _validation(_mapping(validated))
        for decision in DECISIONS:
            for category, items in groups[decision].items():
                totals[category][decision] += len(items)
                totals["total"][decision] += len(items)

        kept = _mapping(row.get("rule_report")).get("kept_edges")
        edges = (
            {tuple(s.split("|", 2)) for s in kept if isinstance(s, str)} if isinstance(kept, list) else None
        )
        # The pipeline initializes the first score to zero. Missing edge sets are not empty sets.
        score = row.get("jaccard")
        if edges is not None and previous is not None:
            score = jaccard_similarity_edges(previous, edges)
        elif edges is not None and not history:
            score = 0.0
        history.append(score)
        previous = edges
        lp_paths.extend(p.relative_to(root).as_posix() for p in sorted(folder.rglob("*.lp")) if p.is_file())
        details.append(
            {
                "iteration": folder.name,
                "total_candidates": candidates,
                "parsed_ok": parsed,
                "jaccard": score,
                "merged": _classify_graph(graph),
                "conflicts": _split_conflicts(conflicts),
                "total_conflicts": len(conflicts),
                "questions": questions,
                "total_questions": len(questions),
                "validated": groups if isinstance(validated, dict) else None,
            }
        )

    last = rounds[-1][1] if rounds else {}
    final = _mapping(report.get("final"))
    actors, usecases, relations = _final_counts(root, final, graph)
    converged = bool(last.get("converged", report.get("converged", False)))
    reason = report.get("stop_reason") or final.get("stop_reason")
    if not reason:
        reason = "converged" if converged else "unknown"
        if not converged and len(rounds) == args.get("max_iters"):
            reason = "max_iters"
    count = sum(it["total_candidates"] for it in details)
    parsed = sum(it["parsed_ok"] for it in details)
    return {
        "run_name": root.resolve().name,
        "backend": args.get("backend", report.get("backend", "unknown")),
        "iterations": len(details),
        "total_candidates": count,
        "parsed_ok": parsed,
        "parse_rate": parsed / count if count else 0.0,
        "converged": converged,
        "stop_reason": reason,
        "final_jaccard": history[-1] if history else None,
        "jaccard_history": history,
        "final_actors": actors,
        "final_usecases": usecases,
        "final_relations": relations,
        "total_conflicts": sum(it["total_conflicts"] for it in details),
        "total_questions": sum(it["total_questions"] for it in details),
        "validated_three_state": totals,
        "asp_lp_files": {"count": len(lp_paths), "paths": lp_paths},
        "iteration_details": details,
    }


def clarification_trace(root: Path, rows: list[dict]) -> tuple[list[dict], dict]:
    """Read the full conflict/answer trail for both HTML and workbench views."""
    report = _read(root / "report.json", {})
    saved = {f"iter_{row.get('iter_index', i)}": row for i, row in enumerate(report.get("iterations", []), 1)}
    trace = []
    for row in rows:
        name = row["iteration"]
        record = saved.get(name, {})
        folder = root if root.name == name and not (root / name).is_dir() else root / name
        # The report includes validation conflicts as well as merge conflicts.
        conflicts = record.get("conflicts") or [c for group in row["conflicts"].values() for c in group]
        trace.append({
            "iteration": name,
            "conflicts": conflicts,
            "questions": _records(row["questions"]),
            "answers": _read(folder / "answers.json", record.get("answers", {})),
        })
    return trace, _read(root / "constraints.json", report.get("constraints", {}))


def _describe(item: dict) -> str:
    label = item.get("name") or f"{item.get('src')} -[{item.get('kind')}]-> {item.get('dst')}"
    evidence = _mapping(item.get("evidence", item))
    fields = [f"{key}={evidence[key]}" for key in ("freq", "confidence", "sources") if key in evidence]
    if item.get("reasons"):
        fields.append(f"reasons={item['reasons']}")
    return " | ".join([str(label), *fields])


def format_run_inspection(run_dir: Path, verbose: bool = False) -> str:
    """Render the same summary as readable text, optionally including evidence."""
    run = summarize_run_dir(run_dir)
    lines = [
        f"Run {run['run_name']} ({run['backend']})",
        f"Iterations: {run['iterations']} | Stop: {run['stop_reason']}",
        f"Parsed: {run['parsed_ok']}/{run['total_candidates']} ({run['parse_rate']:.2%})",
        f"Jaccard: {' -> '.join('-' if v is None else f'{v:.4f}' for v in run['jaccard_history'])}",
        f"Final: {run['final_actors']} actors, {run['final_usecases']} use cases, {run['final_relations']} relations",
        f"Merge conflicts: {run['total_conflicts']} | Questions: {run['total_questions']}",
        f"ASP files: {run['asp_lp_files']['count']}",
        "Validation (all iterations):",
    ]
    for category, counts in run["validated_three_state"].items():
        lines.append(f"  {category}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    for it in run["iteration_details"]:
        lines.append(
            f"{it['iteration']}: parsed={it['parsed_ok']}/{it['total_candidates']} "
            f"conflicts={it['total_conflicts']} questions={it['total_questions']}"
        )
        if it["validated"] is None:
            lines.append("  Validation unavailable")
        if verbose:
            for status, buckets in it["merged"].items():
                for kind, items in buckets.items():
                    lines.extend(f"  {status} {kind}: {_describe(item)}" for item in items)
            for kind, items in it["conflicts"].items():
                for item in items:
                    lines.append(
                        f"  {kind} conflict: {item.get('conflict_type')} "
                        f"{item.get('a')} / {item.get('b')} {item.get('details', {})}"
                    )
            for decision, buckets in (it["validated"] or {}).items():
                for category, items in buckets.items():
                    lines.extend(f"  {decision} {category}: {_describe(item)}" for item in items)
    if verbose:
        lines.extend(run["asp_lp_files"]["paths"])
    return "\n".join(lines)
