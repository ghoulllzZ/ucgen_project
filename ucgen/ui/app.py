"""UCGen Workbench. Launch with ucgen ui from a local checkout."""

from __future__ import annotations

from base64 import b64encode
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import plotly.graph_objects as go
import streamlit as st

from ucgen.benchmark import summarize_benchmark_dir
from ucgen.inspect_utils import CATEGORIES, DECISIONS, clarification_trace
from ucgen.report_html import render_html_report
from ucgen.svg_render import render_puml_to_svg
from ucgen.types import PlantUMLParseError
from ucgen.ui.data import (
    EXPERIMENT,
    MODEL_NAMES,
    PROJECT,
    comparison_rows,
    discover_runs,
    iteration_rows,
    load_run,
    validation_rows,
)
from ucgen.ui.runner import run_live

SAVED = "Saved Run / Benchmark Explorer"
LIVE = "Live 7-Stage Pipeline Runner"
PROVIDERS = ("openai", "deepseek", "qwen", "doubao", "gemini", "grok")
TEAL, BLUE, ORANGE = "#087F78", "#2861A7", "#C36126"


def saved_run() -> Path | None:
    runs = discover_runs()
    names = list(runs)
    default = "experiment_01/out_qwen"
    selection = st.selectbox(
        "Benchmark run", [*names, "Custom directory"], index=names.index(default) if default in names else 0
    )
    if selection in runs:
        return runs[selection]
    path = st.text_input("Run directory", placeholder="Path containing report.json").strip()
    return Path(path).expanduser() if path else None


def live_run() -> Path | None:
    examples = {p.stem: p for p in sorted((PROJECT / "examples").glob("*.txt"))}
    example = st.selectbox("Requirements", [*examples, "Custom text"])
    initial = examples[example].read_text(encoding="utf-8-sig") if example in examples else ""
    requirements = st.text_area("Edit or paste Chinese requirements", initial, height=175, key=example)
    backend = st.selectbox("Backend", ("mock", *PROVIDERS, "multi"))
    models = []
    if backend == "mock":
        st.caption("Offline demo · MockLLM generates graph-editor candidates. Validation uses your text.")
    else:
        st.caption(
            "Requirements go to the selected providers. Configure credentials in config.yaml or the environment."
        )
        if backend == "multi":
            models = st.multiselect("Providers", PROVIDERS, default=["openai", "qwen"])
    max_iters = st.slider("Maximum iterations", 1, 8, 4)
    n_samples = st.slider("Samples per model", 2, 10, 6)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.9, 0.05)
    threshold = st.slider("Jaccard threshold", 0.5, 1.0, 0.98, 0.01)
    seed = st.number_input("Seed", value=7, step=1)
    st.caption("Clarification questions use their default answers.")
    if st.button(
        "Run",
        type="primary",
        use_container_width=True,
        disabled=not requirements.strip() or (backend == "multi" and not models),
    ):
        workspace = TemporaryDirectory(prefix="ucgen-")
        try:
            with st.spinner("Running the pipeline…"):
                count = run_live(
                    Path(workspace.name),
                    requirements,
                    backend=backend,
                    models=models,
                    max_iters=max_iters,
                    n_samples=n_samples,
                    temperature=temperature,
                    seed=seed,
                    jaccard_threshold=threshold,
                )
        except Exception as exc:
            workspace.cleanup()
            st.error(f"Pipeline failed ({type(exc).__name__}). Check the configuration and input.")
            return None
        # Retain files across widget reruns. TemporaryDirectory cleans up on replacement/session expiry.
        st.session_state.result = workspace, count
    if "result" not in st.session_state:
        return None
    workspace, count = st.session_state.result
    if count:
        st.warning(f"Provider calls failed. MockLLM generated {count} fallback candidates.")
    return Path(workspace.name) / "run"


def metrics(run: dict) -> None:
    score = run["final_jaccard"]
    parsed = f"{run['parse_rate']:.1%}" if run["total_candidates"] else "—"
    values = [
        ("Backend", MODEL_NAMES.get(run["backend"], run["backend"])),
        ("Iterations", run["iterations"]),
        ("Candidate parse rate", parsed),
        ("Convergence", "Converged" if run["converged"] else run["stop_reason"].replace("_", " ")),
        ("Final Jaccard", f"{score:.3f}" if score is not None else "—"),
        (
            "Actors / Use cases / Relations",
            f"{run['final_actors']} / {run['final_usecases']} / {run['final_relations']}",
        ),
        ("ASP programs (.lp)", run["asp_lp_files"]["count"]),
    ]
    items = "".join(f"<div><dt>{label}</dt><dd>{escape(str(value))}</dd></div>" for label, value in values)
    st.markdown(
        f"""
    <style>
    .uc-strip {{display:flex;flex-wrap:wrap;justify-content:space-between;gap:1rem;
        background:#19344d;color:white;border-radius:12px;padding:1.25rem;margin:0}}
    .uc-strip dt {{color:#bce7e5;font:500 .83rem 'Segoe UI',sans-serif}}
    .uc-strip dd {{margin:.3rem 0 0;font:600 1.1rem Consolas,monospace}}
    .uc-canvas {{border:1px solid #c9dbe8;border-radius:12px;overflow:auto;
        background:white radial-gradient(#d6e5f0 1px,transparent 1px) 0 0/16px 16px}}
    .uc-canvas img {{display:block;width:100%;min-width:520px}}
    </style><dl class="uc-strip">{items}</dl>""",
        unsafe_allow_html=True,
    )


def diagram(root: Path, run: dict) -> None:
    source = root / "final_usecase.puml"
    if source.is_file():
        text = source.read_text(encoding="utf-8-sig")
        canvas, code = st.columns([3, 2])
        with canvas:
            try:
                svg = render_puml_to_svg(text)
            except PlantUMLParseError as exc:
                st.warning(f"Cannot render the saved diagram. {exc}")
            else:
                data = b64encode(svg.encode()).decode()
                st.markdown(
                    f'<div class="uc-canvas"><img alt="Final use case diagram" src="data:image/svg+xml;base64,{data}"></div>',
                    unsafe_allow_html=True,
                )
                st.download_button("Download SVG", svg, "final_usecase.svg", "image/svg+xml")
        with code:
            st.caption("final_usecase.puml")
            with st.container(height=360):
                st.code(text, language="text")
            st.download_button("Download PlantUML", text, source.name, "text/plain")
    else:
        st.info("No final_usecase.puml was saved for this run.")
    st.download_button(
        "Download standalone report", render_html_report(root, run), "report.html", "text/html"
    )


def plot(fig: go.Figure) -> None:
    fig.update_layout(
        height=320,
        margin=dict(l=8, r=12, t=32, b=10),
        legend=dict(orientation="h", y=1.04, yanchor="bottom"),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def dynamics(run: dict) -> None:
    rows = iteration_rows(run)
    x = [r["Iteration"] for r in rows]
    left, right = st.columns(2)
    with left:
        st.subheader("Jaccard similarity")
        curve = go.Figure(
            go.Scatter(x=x, y=run["jaccard_history"], mode="lines+markers", line_color=TEAL, name="Jaccard")
        )
        threshold = run["threshold"]
        curve.add_hline(
            y=threshold,
            line_dash="dash",
            line_color=ORANGE,
            annotation_text=f"Threshold {threshold:g}",
            annotation_position="top left",
        )
        curve.update_yaxes(range=[-0.04, 1.15])
        plot(curve)
    with right:
        st.subheader("Conflicts and clarification")
        fig = go.Figure()
        for key, color in (("Merge conflicts", BLUE), ("Questions", ORANGE)):
            fig.add_bar(name=key, x=x, y=[row[key] for row in rows], marker_color=color)
        plot(fig)
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        "Iteration 1 starts at zero. Later scores compare the retained relations with the preceding iteration."
    )


def validation(root: Path, run: dict) -> None:
    st.subheader("Neuro-symbolic validation")
    rows = {row["iteration"]: row for row in run["iteration_details"]}
    a, b, c = st.columns(3)
    iteration = a.selectbox("Iteration", list(rows))
    decision = b.selectbox("Decision", ["all", *DECISIONS])
    category = c.selectbox("Element category", ["all", *CATEGORIES])
    records = validation_rows(rows[iteration], decision, category)
    if records:
        st.dataframe(records, use_container_width=True, hide_index=True)
    else:
        st.info("No saved decisions match these filters.")
    paths = [
        p for p in run["asp_lp_files"]["paths"] if p.startswith(iteration + "/") or root.name == iteration
    ]
    if paths:
        with st.expander(f"ASP trace · {len(paths)} programs"):
            path = st.selectbox("ASP program", paths)
            st.code((root / path).read_text(encoding="utf-8-sig"), language="prolog")
    else:
        st.caption("No ASP program in this iteration. Explore asp_showcase to inspect saved .lp files.")


def clarification(root: Path, run: dict) -> None:
    st.subheader("Clarification loop")
    trace, constraints = clarification_trace(root, run["iteration_details"])
    for row in trace:
        conflicts, questions, answers = row["conflicts"], row["questions"], row["answers"]
        with st.expander(
            f"{row['iteration']} · {len(conflicts)} conflicts → {len(questions)} questions → {len(answers)} answers"
        ):
            st.json(conflicts, expanded=False)
            if questions:
                st.dataframe(
                    [
                        {
                            "ID": q.get("id"),
                            "Question": q.get("prompt"),
                            "Answer": str(answers.get(q.get("id"), "—")),
                        }
                        for q in questions
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
            elif answers:
                st.json(answers)
    with st.expander("Final constraints · constraints.json"):
        st.json(constraints)


def comparison() -> None:
    st.subheader("Experiment 01 · Cross-model comparison")
    if not EXPERIMENT.is_dir():
        st.info("Open the workbench from a checkout with benchmarks/experiment_01 to compare models.")
        return
    summary = summarize_benchmark_dir(EXPERIMENT)
    stats = summary["aggregate"]
    st.write(
        f"{stats['total_parsed_ok']}/{stats['total_candidates']} candidates parsed "
        f"({stats['overall_parse_rate']:.0%}) · {stats['converged_runs']}/{stats['total_runs']} runs converged "
        f"in {stats['min_iters']}–{stats['max_iters']} iterations"
    )
    rows = comparison_rows(summary)
    st.dataframe(rows, hide_index=True, use_container_width=True)
    fig = go.Figure()
    for state, color in zip(DECISIONS, (TEAL, ORANGE, "#DBA224")):
        fig.add_bar(
            name=state.title(),
            x=[r["Backend"] for r in rows],
            y=[r[state.title()] for r in rows],
            marker_color=color,
            texttemplate="%{y}",
            textposition="outside",
        )
    fig.update_layout(barmode="group", yaxis_title="Decisions across all iterations")
    plot(fig)


def main() -> None:
    st.set_page_config(page_title="UCGen Workbench", layout="wide")
    st.title("UCGen Workbench")
    with st.sidebar:
        mode = st.radio("Mode", [SAVED, LIVE])
        root = saved_run() if mode == SAVED else live_run()
    if root is None:
        st.info(
            "Enter a saved run directory." if mode == SAVED else "Review the requirements, then select Run."
        )
        return
    try:
        run = load_run(root)
        st.caption(root.name if mode == SAVED else "Latest live run · automatic clarification")
        metrics(run)
        uml, rounds, evidence, loop = st.tabs(
            [
                "UML & PlantUML",
                "Convergence & iterations",
                "Validation & ASP trace",
                "Clarification & benchmarks",
            ]
        )
        with uml:
            diagram(root, run)
        if run["iteration_details"]:
            with rounds:
                dynamics(run)
            with evidence:
                validation(root, run)
        else:
            rounds.info("No iterations were saved.")
            evidence.info("No validation records were saved.")
        with loop:
            clarification(root, run)
            comparison()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        st.error(f"Could not read the run artifacts. {exc}")


if __name__ == "__main__":
    main()
