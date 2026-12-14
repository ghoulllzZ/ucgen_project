import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ucgen.inspect_utils import summarize_run_dir
from ucgen.interaction import apply_answers_to_constraints, collect_answers, generate_questions
from ucgen.merge import jaccard_similarity_edges
from ucgen.types import Conflict, Constraints

ROOT = Path(__file__).resolve().parents[1]


def test_question_targets_and_offline_defaults():
    questions = generate_questions(
        [
            Conflict(conflict_type="actor_uncertain", a="用户", b="", details={"freq": 0.8}),
            Conflict(conflict_type="usecase_uncertain", a="打印", b=""),
            Conflict(conflict_type="edge_presence_uncertain", a="移动图形", b="选择图形"),
            Conflict(conflict_type="extend_missing_condition", a="等比例缩放", b="调整尺寸"),
        ]
    )
    assert [q["id"] for q in questions] == ["q1", "q2", "q3", "q4"]
    answers = collect_answers(questions, interactive=False)
    assert answers == {"q1": "yes", "q2": "no", "q3": "yes", "q4": "按住Shift时"}
    constraints = apply_answers_to_constraints(Constraints(), questions, answers)
    assert constraints.keep_actors == ["用户"]
    assert constraints.forbid_usecases == ["打印"]
    assert constraints.must_include == [{"base": "移动图形", "included": "选择图形"}]
    assert constraints.extend[0]["condition"] == "按住Shift时"
    assert apply_answers_to_constraints(constraints, questions, answers) == constraints


def test_choice_forbids_other_kind_and_preserves_input():
    questions = generate_questions(
        [
            Conflict(conflict_type="edge_kind_mismatch", a="Print", b="View"),
            Conflict(conflict_type="relation_unknown", a="Email", b="View", details={"kind": "extend"}),
        ]
    )
    original = Constraints()
    updated = apply_answers_to_constraints(original, questions, {"q1": "include", "q2": "NONE"})
    assert not original.must_include and not original.forbid_extend
    assert updated.must_include == [{"base": "Print", "included": "View"}]
    assert updated.forbid_extend == [
        {"extension": "Print", "base": "View"},
        {"extension": "Email", "base": "View"},
    ]


def test_jaccard_edge_sets_preserve_kind_and_direction():
    a = ("a", "include", "b")
    b = ("b", "include", "a")
    c = ("a", "extend", "b")
    assert jaccard_similarity_edges(set(), set()) == 1
    assert jaccard_similarity_edges({a}, set()) == 0
    assert jaccard_similarity_edges({a, b}, {a, c}) == pytest.approx(1 / 3)


def test_mock_pipeline_converges_on_stable_edges(tmp_path):
    # MockLLM seeds incorporate hash(model_name). Pin it in a fresh interpreter.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ucgen",
            "run",
            "--req",
            str(ROOT / "examples/req_graph_editor.txt"),
            "--out",
            str(tmp_path),
            "--backend",
            "mock",
            "--no-interactive",
            "--max-iters",
            "5",
            "--render",
            "off",
        ],
        env={**os.environ, "PYTHONHASHSEED": "0"},
        check=True,
        capture_output=True,
    )
    run = summarize_run_dir(tmp_path)
    assert 2 <= run["iterations"] <= 5
    assert run["jaccard_history"][0] == 0 and run["final_jaccard"] == 1
    assert run["converged"] and run["parse_rate"] == 1
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    previous, last = report["iterations"][-2:]
    assert last["rule_report"]["kept_edges"] == previous["rule_report"]["kept_edges"]
    assert not (tmp_path / "final_usecase.svg").exists()
