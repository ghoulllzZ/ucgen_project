"""Build a self-contained, offline run report from saved artifacts only."""

from __future__ import annotations

import json
from html import escape
from math import ceil
from pathlib import Path

from .inspect_utils import DECISIONS, clarification_trace, summarize_run_dir
from .svg_render import render_puml_to_svg
from .types import PlantUMLParseError


def _html(value) -> str:
    return escape(str(value))


def _json(data) -> str:
    return f"<pre>{_html(json.dumps(data, ensure_ascii=False, indent=2))}</pre>"


def _score(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _metrics(run: dict) -> str:
    values = [
        ("Backend", run["backend"]),
        ("Iterations", run["iterations"]),
        ("Parse rate", f"{run['parse_rate']:.1%}" if run["total_candidates"] else "—"),
        ("Convergence", "Converged" if run["converged"] else "Not converged"),
        ("Final Jaccard", _score(run["final_jaccard"])),
        (
            "Actors / Use cases / Relations",
            f"{run['final_actors']} / {run['final_usecases']} / {run['final_relations']}",
        ),
        ("ASP files (.lp)", run["asp_lp_files"]["count"]),
    ]
    return (
        "<dl>"
        + "".join(f"<div><dt>{key}</dt><dd>{_html(value)}</dd></div>" for key, value in values)
        + "</dl>"
    )


def _diagram(root: Path) -> str:
    source = root / "final_usecase.puml"
    if not source.is_file():
        return "<p>This run has no saved final_usecase.puml.</p>"
    text = source.read_text(encoding="utf-8-sig")
    try:
        diagram = render_puml_to_svg(text, "Final UML Use Case Diagram")
    except PlantUMLParseError as exc:
        diagram = f"<p>Unable to render diagram. {_html(exc)}</p>"
    return f"""<div class="diagram scroll">{diagram}</div>
    <div class="toolbar"><h3>PlantUML source</h3>
    <button id="copy" type="button" aria-live="polite">Copy source</button></div>
    <pre id="source">{_html(text)}</pre>"""


def _chart(rows: list[dict]) -> str:
    if not rows:
        return "<p>No iterations recorded.</p>"
    maximum = 4 * max(1, ceil(max(max(r["total_conflicts"], r["total_questions"]) for r in rows) / 4))
    step = 780 / len(rows)
    parts = [
        '<div class="keys"><span>Jaccard similarity</span><span>Merge conflicts</span><span>Questions</span></div>',
        '<div class="scroll"><svg class="plot" viewBox="0 0 900 268" role="img" '
        'aria-label="Jaccard similarity on left axis and counts on right axis by iteration" '
        'font-size="13" fill="#526777" text-anchor="middle">',
    ]
    for i in range(5):
        y = 222 - i * 48
        parts.append(
            f'<path d="M60 {y}H840" stroke="#dce6ed"/>'
            f'<text x="31" y="{y + 4}">{i / 4:g}</text>'
            f'<text x="870" y="{y + 4}">{i * maximum // 4}</text>'
        )
    points = []
    for i, row in enumerate(rows):
        x = 60 + step * (i + 0.5)
        name = _html(row["iteration"])
        parts.append(f'<text x="{x:g}" y="250">{name}</text>')
        for dx, key, color in [(-22, "total_conflicts", "#e79b43"), (2, "total_questions", "#72b9d7")]:
            count = row[key]
            h = count * 192 / maximum
            parts.append(
                f'<rect x="{x + dx:g}" y="{222 - h:g}" width="20" height="{h:g}" rx="3" '
                f'fill="{color}"><title>{name} · {key[6:]} · {count}</title></rect>'
            )
        score = row["jaccard"]
        if score is not None:
            y = 222 - score * 192
            op = "M" if i == 0 or rows[i - 1]["jaccard"] is None else "L"
            points.append(f"{op}{x:g} {y:g}")
            parts.append(
                f'<circle cx="{x:g}" cy="{y:g}" r="5" fill="#087469" stroke="white" '
                f'stroke-width="2"><title>{name} · Jaccard · {_score(score)}</title></circle>'
            )
    if points:
        parts.append(f'<path d="{" ".join(points)}" fill="none" stroke="#087469" stroke-width="2.5"/>')
    parts.append("</svg></div>")
    return "".join(parts)


def _dynamics(rows: list[dict]) -> str:
    body = []
    for row in rows:
        counts = [sum(map(len, (row["validated"] or {}).get(d, {}).values())) for d in DECISIONS]
        cells = "".join(f"<td>{count if row['validated'] else '—'}</td>" for count in counts)
        body.append(f"""<tr><th>{_html(row["iteration"])}</th>
        <td>{row["parsed_ok"]} / {row["total_candidates"]}</td><td>{_score(row["jaccard"])}</td>
        <td>{row["total_conflicts"]}</td><td>{row["total_questions"]}</td>{cells}</tr>""")
    return f"""<h2>Convergence &amp; Iteration Dynamics</h2>{_chart(rows)}
    <div class="scroll"><table><thead><tr><th>Iteration</th><th>Parsed</th><th>Jaccard</th>
    <th>Merge conflicts</th><th>Questions</th><th>Accept</th><th>Reject</th><th>Unknown</th></tr></thead>
    <tbody>{"".join(body)}</tbody></table></div>"""


def _decision_row(iteration: str, decision: str, category: str, item: dict) -> str:
    kind = {"actors": "Actor", "usecases": "Use case", "relations": "Relation"}[category]
    label = item.get("name") or f"{item.get('src')} → {item.get('dst')}"
    if category == "relations":
        kind += " · " + _html(item.get("kind", ""))
    reasons = item.get("reasons") or []
    if isinstance(reasons, list):
        reasons = " · ".join(map(str, reasons))
    evidence = dict(item.get("evidence") or {})
    sources = evidence.pop("sources", item.get("sources", []))
    if isinstance(sources, list):
        sources = ", ".join(map(str, sources))
    details = ""
    if evidence:
        details = f"<details><summary>Evidence</summary>{_json(evidence)}</details>"
    return f"""<tr data-iteration="{iteration}" data-decision="{decision}">
    <td>{iteration}</td><td><small>{kind}</small>{_html(label)}</td>
    <td><span class="badge {decision}">{decision}</span></td>
    <td>{_html(reasons)}{details}</td><td class="sources">{_html(sources)}</td></tr>"""


def _validation(root: Path, run: dict) -> str:
    options = []
    body = []
    for row in run["iteration_details"]:
        iteration = _html(row["iteration"])
        options.append(f"<option>{iteration}</option>")
        for decision, groups in (row["validated"] or {}).items():
            for category, items in groups.items():
                body.extend(_decision_row(iteration, decision, category, item) for item in items)
    programs = []
    for path in run["asp_lp_files"]["paths"]:
        code = (root / path).read_text(encoding="utf-8-sig")
        programs.append(f"<details><summary>{_html(path)}</summary><pre>{_html(code)}</pre></details>")
    asp = "<h3>ASP programs</h3>" + "".join(programs) if programs else ""
    choices = "".join(f'<option value="{d}">{d}</option>' for d in DECISIONS)
    return f"""<h2>Neuro-Symbolic Validation (Three-State)</h2>
    <div class="toolbar"><label>Iteration <select id="iteration"><option value="all">All</option>
    {"".join(options)}</select></label>
    <label>Decision <select id="decision"><option value="all">All</option>{choices}</select></label>
    <output id="matches" aria-live="polite">{len(body)} elements</output></div>
    <div class="scroll evidence"><table><thead><tr><th>Iteration</th><th>Element</th>
    <th>Decision</th><th>Reasons &amp; evidence</th><th>Sources</th></tr></thead>
    <tbody id="records">{"".join(body)}</tbody></table></div>{asp}"""


def _trace(root: Path, rows: list[dict]) -> str:
    trace, constraints = clarification_trace(root, rows)
    parts = ["<h2>Clarification Loop &amp; Constraints</h2>"]
    for i, row in enumerate(trace):
        name = row["iteration"]
        answers = row["answers"]
        conflicts = row["conflicts"]
        questions = row["questions"]
        parts.append(f"""<details {"open" if i == 0 else ""}><summary>{_html(name)} ·
        {len(conflicts)} conflicts → {len(questions)} questions → {len(answers)} answers</summary>
        <details><summary>Merge and validation conflicts</summary>{_json(conflicts)}</details>""")
        if questions:
            parts.append(
                '<div class="scroll"><table><thead><tr><th>ID</th><th>Question</th>'
                "<th>Answer</th></tr></thead><tbody>"
            )
            for q in questions:
                qid = q.get("id", "")
                answer = answers.get(qid, "—")
                parts.append(
                    f"<tr><th>{_html(qid)}</th><td>{_html(q.get('prompt', ''))}</td>"
                    f"<td>{_html(answer)}</td></tr>"
                )
            parts.append("</tbody></table></div>")
        elif answers:
            parts.append(_json(answers))
        parts.append("</details>")
    parts.append(f"<h3>constraints.json</h3>{_json(constraints)}")
    return "".join(parts)


_CSS = """
:root { color-scheme:light; --ink:#19344d; --muted:#506879; --line:#d8e4eb; --accent:#087469;
        --mono:Consolas, "SFMono-Regular", monospace; }
* { box-sizing:border-box }
body { margin:0; background:#eff5f8; color:var(--ink);
       font:15px/1.55 "Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif }
main { width:min(1180px,96%); margin:32px auto 64px }
header { background:var(--ink); padding:26px 30px; border-radius:16px 16px 0 0; color:white }
h1,h2,h3,dl,dd,pre { margin:0 }
h1 { font-size:clamp(21px,3vw,32px); line-height:1.3; font-weight:600; overflow-wrap:anywhere }
h2 { font-size:22px; margin-bottom:20px }
h3 { font-size:17px; margin:22px 0 12px }
header small { display:flex; align-items:center; gap:10px; color:#93e4dc; font:700 13px var(--mono);
               letter-spacing:.09em; margin-bottom:10px }
dl { display:flex; gap:18px 30px; flex-wrap:wrap; justify-content:space-between;
     border-top:1px solid #3c556b; padding-top:18px; margin-top:22px }
dt { font-size:12px; color:#bcd3e3 }
dd { font:600 18px/1.7 var(--mono); overflow-wrap:anywhere }
nav,section { background:white; border:1px solid var(--line); border-top:none }
nav { display:flex; padding:0 20px; overflow:auto }
button,select { font:inherit; font-weight:600; color:var(--ink); cursor:pointer; white-space:nowrap;
                background:white; border:1px solid #bbccd8; border-radius:7px; padding:7px 14px }
nav button { border:none; border-bottom:3px solid transparent; border-radius:0; padding:15px 19px 12px }
button:hover,summary:hover { background:#f0f7fa }
button[aria-selected=true] { color:var(--accent); border-color:currentColor }
:focus-visible { outline:3px solid #2b8bd0; outline-offset:-3px }
section { border-radius:0 0 16px 16px; padding:26px 30px; box-shadow:0 10px 24px #19344d08 }
.scroll,pre { overflow:auto }
.diagram { background:radial-gradient(#d8e4eb .9px,transparent 1px) 0 0/16px 16px; border:1px solid var(--line);
           border-radius:12px; padding:12px }
.diagram svg,.plot { display:block; width:100%; height:auto; min-width:580px; max-width:960px; margin:auto }
.toolbar,.keys { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin:18px 0 12px }
.toolbar h3 { margin:0 auto 0 0 }
output { margin-left:auto; color:var(--muted) }
pre { font:13px/1.65 var(--mono); background:#142c40; color:#d6ecf5; padding:18px; max-height:440px;
      border-radius:9px; tab-size:2 }
.keys { justify-content:center; gap:20px; font-size:14px }
.keys span:before { content:""; display:inline-block; width:12px; height:10px; margin-right:6px;
                    border-radius:2px; background:var(--accent) }
.keys span:first-child:before { height:3px; vertical-align:middle }
.keys span:nth-child(2):before { background:#e79b43 }
.keys span:last-child:before { background:#72b9d7 }
table { border-spacing:0; width:100%; text-align:left; font-variant-numeric:tabular-nums; font-size:14px }
td,th { padding:12px; border-bottom:1px solid var(--line); vertical-align:top }
th { white-space:nowrap }
thead th { position:sticky; top:0; background:#eef5f8; color:var(--muted) }
tbody tr:hover { background:#f8fbfc }
td small { display:block; color:var(--muted); white-space:nowrap; margin-bottom:3px }
.evidence { max-height:65vh }
.evidence table { min-width:825px }
.evidence td:nth-child(2) { width:21% }
.evidence td:nth-child(4) { width:37% }
.evidence td { overflow-wrap:anywhere }
.sources { font:12px/1.65 var(--mono); color:var(--muted) }
.badge { display:inline-block; font:600 13px var(--mono); padding:4px 9px; border-radius:6px }
.accept { color:#00665c; background:#dbf4ef }
.reject { color:#a42e39; background:#ffe7e8 }
.unknown { color:#884300; background:#fff0d8 }
details { margin:10px 0; border:1px solid var(--line); border-radius:9px }
summary { cursor:pointer; color:var(--accent); font-weight:600; padding:12px; overflow-wrap:anywhere }
details details { margin:0 12px 12px }
td details { border:0; margin:2px 0 0 }
td summary { font-size:13px; padding:2px 0 }
td pre { max-width: min(420px,40vw); white-space:pre-wrap; overflow-wrap:anywhere }
@media(max-width:700px) {
  main { margin:8px auto }
  nav { padding:0 }
  nav button { padding:12px }
  header,section { padding:16px }
  dl { display:grid; grid-template-columns:1fr 1fr; gap:10px }
  dd { font-size:15px }
  .diagram { padding:0 }
}
"""

_JS = """
const tabs = [...document.querySelectorAll('[role=tab]')];
function selectTab(active) {
  for (const tab of tabs) {
    const selected = tab === active;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !selected;
  }
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', event => {
    const next = {ArrowRight:index+1, ArrowLeft:index-1, Home:0, End:tabs.length-1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const target = tabs[(next+tabs.length)%tabs.length];
    selectTab(target);
    target.focus();
  });
});
const iteration = document.getElementById('iteration');
const decision = document.getElementById('decision');
function filterRows() {
  let visible = 0;
  for (const row of document.querySelectorAll('#records tr')) {
    row.hidden = (iteration.value !== 'all' && row.dataset.iteration !== iteration.value)
              || (decision.value !== 'all' && row.dataset.decision !== decision.value);
    if (!row.hidden) visible++;
  }
  document.getElementById('matches').textContent = visible + ' elements';
}
iteration.addEventListener('change', filterRows);
decision.addEventListener('change', filterRows);
filterRows();
const copy = document.getElementById('copy');
if (copy) copy.addEventListener('click', async () => {
  const source = document.getElementById('source');
  let copied = false;
  try {
    await navigator.clipboard.writeText(source.textContent);
    copied = true;
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(source);
    try { copied = document.execCommand('copy'); } catch {}
    if (copied) selection.removeAllRanges();
  }
  copy.textContent = copied ? 'Copied' : 'Selected · press Ctrl/Cmd+C';
  setTimeout(() => { copy.textContent = 'Copy source'; }, 2400);
});
"""


def render_html_report(run_dir: Path, run: dict) -> str:
    """Render trusted markup only. Saved model output stays escaped in text nodes."""
    name = _html(run["run_name"])
    rows = run["iteration_details"]
    panels = [
        ("diagram", "Final diagram", _diagram(run_dir)),
        ("dynamics", "Convergence", _dynamics(rows)),
        ("validation", "Validation", _validation(run_dir, run)),
        ("clarification", "Clarification", _trace(run_dir, rows)),
    ]
    tabs = []
    sections = []
    for i, (key, label, content) in enumerate(panels):
        tabs.append(
            f'<button role="tab" id="tab-{key}" aria-controls="{key}" '
            f'aria-selected="{str(i == 0).lower()}" tabindex="{-1 if i else 0}">{label}</button>'
        )
        sections.append(
            f'<section id="{key}" role="tabpanel" aria-labelledby="tab-{key}" '
            f'tabindex="0"{" hidden" if i else ""}>{content}</section>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UCGen · {name}</title><style>{_CSS}</style></head>
<body><main><header><small>
<svg width="38" height="22" viewBox="0 0 38 22" aria-hidden="true" stroke="currentColor" fill="none"
stroke-width="1.6"><ellipse cx="9" cy="11" rx="8" ry="5"/><path d="M17 11L26 5M17 11L26 17"/>
<ellipse cx="31" cy="5" rx="6" ry="4"/><ellipse cx="31" cy="17" rx="6" ry="4"/></svg>
UCGEN / RUN REPORT</small><h1>{name}</h1>{_metrics(run)}</header>
<nav role="tablist" aria-label="Run report">{"".join(tabs)}</nav>
{"".join(sections)}</main><script>{_JS}</script></body></html>
"""


def generate_html_report(run_dir: Path, out_html: Path | None = None) -> Path:
    page = render_html_report(run_dir, summarize_run_dir(run_dir))
    output = out_html or run_dir / "report.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output
