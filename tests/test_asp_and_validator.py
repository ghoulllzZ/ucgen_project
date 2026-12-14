import pytest

from ucgen import asp_reasoner
from ucgen.merge import merge_candidates
from ucgen.plantuml import parse_plantuml_usecase_diagram
from ucgen.reasoning import PythonRuleEngine
from ucgen.types import Constraints, EdgeKey
from ucgen.validator import validate_all


@pytest.fixture
def merged():
    diagram = parse_plantuml_usecase_diagram("""actor User
(Edit)
(Save)
(Preview)
User --> Edit
Edit ..> Save : include
Preview ..> Edit : extend
""")
    return merge_candidates({"sample": diagram})


def test_rule_engine_requests_extend_condition_and_respects_forbidden_edge(merged):
    result = PythonRuleEngine().decide(
        merged, "", Constraints(forbid_include=[{"base": "Edit", "included": "Save"}])
    )
    assert result.kept_edges == {EdgeKey("User", "assoc", "Edit")}
    assert result.dropped_edges == {EdgeKey("Edit", "include", "Save")}
    assert [c.conflict_type for c in result.unresolved_conflicts] == ["extend_missing_condition"]


def test_rule_engine_accepts_explicit_condition(merged):
    constraints = Constraints(extend=[{"base": "Edit", "extension": "Preview", "condition": "on request"}])
    result = PythonRuleEngine().decide(merged, "", constraints)
    assert EdgeKey("Preview", "extend", "Edit") in result.kept_edges
    assert result.unresolved_conflicts == []


def _exercise_solver(tmp_path, monkeypatch, expected_asp):
    monkeypatch.setenv("UCGEN_ASP_DUMP_DIR", str(tmp_path))
    prune = asp_reasoner.asp_prune_usecases(
        ["Shape", "Circle", "Square"],
        {"Circle", "Square"},
        [("Circle", "Shape"), ("Square", "Shape")],
        keep_usecases={"Square"},
    )
    assert prune.used_asp is expected_asp
    assert prune.drop_map == {"Circle": ["Shape"]}
    result = asp_reasoner.asp_check_extend_causality(
        [
            {"src": "Print", "dst": "View", "key": "Print|extend|View"},
            {"src": "Send", "dst": "View", "key": "Send|extend|View", "condition": "online"},
            {"src": "Save", "dst": "Edit", "key": "Save|extend|Edit", "extension_point": "exit"},
        ]
    )
    assert result.used_asp is expected_asp
    assert result.bad_pairs == {"Print|extend|View"}
    assert "#show bad/1." in (tmp_path / "asp_extend.lp").read_text(encoding="utf-8")
    assert "#show drop/3." in (tmp_path / "asp_prune.lp").read_text(encoding="utf-8")


def test_solver_falls_back_without_clingo(tmp_path, monkeypatch):
    monkeypatch.setattr(asp_reasoner, "clingo", None)
    assert not asp_reasoner.clingo_available()
    _exercise_solver(tmp_path, monkeypatch, False)


def test_real_clingo(tmp_path, monkeypatch):
    pytest.importorskip("clingo")
    _exercise_solver(tmp_path, monkeypatch, True)


def test_validator_three_states_and_evidence(merged, monkeypatch):
    monkeypatch.delenv("UCGEN_ASP_DUMP_DIR", raising=False)
    report, conflicts = validate_all("User can Edit", merged, Constraints(forbid_usecases=["Save"]))
    assert report.actors[0].decision == "accept"
    assert {u.name: u.decision for u in report.usecases} == {
        "Edit": "accept",
        "Save": "reject",
        "Preview": "unknown",
    }
    assert any(c.a == "Preview" and c.conflict_type == "usecase_uncertain" for c in conflicts)
    assert any(r.kind == "include" and r.decision == "unknown" for r in report.relations)
    for item in report.actors + report.usecases + report.relations:
        assert item.reasons and item.evidence["sources"] == ["sample"]
