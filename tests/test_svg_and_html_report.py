import json
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
from typer.testing import CliRunner

from ucgen.cli import app
from ucgen.render import render_plantuml
from ucgen.report_html import generate_html_report
from ucgen.svg_render import render_diagram_svg, render_puml_file_to_svg, render_puml_to_svg
from ucgen.types import DiagramIR, Relation

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
NS = "{http://www.w3.org/2000/svg}"
PUML = """@startuml
actor "用户 & 管理员" as U
(编辑) as A
(选择图形) as B
(等比例缩放) as C
(修改) as D
U --> A
A ..> B : <<include>>
C ..> A : <<extend>> condition=按住Shift
A --|> D
@enduml
"""


def test_chinese_svg_labels_and_uml_markers():
    svg = render_puml_to_svg(PUML)
    root = ET.fromstring(svg)
    assert root.tag == NS + "svg"
    assert "Microsoft YaHei" in root.get("font-family")
    assert len(root.findall(f".//{NS}ellipse")) == 4
    labels = [text.text for text in root.iter(NS + "text")]
    assert {"用户 & 管理员", "选择图形", "<<include>>", "<<extend>> 按住Shift"} <= set(labels)
    assert {m.get("id") for m in root.iter(NS + "marker")} == {"uc-include", "uc-extend", "uc-generalize"}
    edges = root.findall(NS + "path")[:4]
    assert edges[0].get("marker-end") is None and edges[0].get("stroke-dasharray") is None
    assert edges[1].get("stroke") != edges[2].get("stroke")
    for edge, kind in zip(edges[1:], ("include", "extend", "generalize")):
        assert edge.get("marker-end") == f"url(#uc-{kind})"
        assert bool(edge.get("stroke-dasharray")) == (kind != "generalize")


@pytest.mark.parametrize(
    "actors,cases", [(set(), set()), ({"A"}, set()), (set(), {"打印"}), ({"A"}, {"打印"})]
)
def test_empty_or_singleton_diagram(actors, cases):
    ir = DiagramIR(actors, cases, [], {})
    root = ET.fromstring(render_diagram_svg(ir))
    assert len(list(root.iter(NS + "circle"))) == len(actors)
    assert len(list(root.iter(NS + "ellipse"))) == len(cases)
    assert int(root.get("width")) > 0 and int(root.get("height")) > 0


def test_parallel_dependencies_have_distinct_routes():
    root = ET.fromstring(render_puml_to_svg("A ..> B : include\nA ..> B : extend"))
    first, second = root.findall(NS + "path")[:2]
    assert first.get("d") != second.get("d")
    labels = [t.get("y") for t in root.iter(NS + "text") if t.text.startswith("<<")]
    assert len(set(labels)) == 2


def test_long_labels_xml_escaping_and_self_loop():
    name = '保存<草稿> & "定稿"' + "选择需要导出的所有文档" * 5
    ir = DiagramIR({"读者"}, {name}, [Relation(name, "extend", name, condition="需要确认" * 20)], {})
    title = '<Title> & "Quotes"'
    root = ET.fromstring(render_diagram_svg(ir, title))
    assert root.findtext(NS + "title") == title
    group = next(g for g in root.findall(NS + "g") if g.find(NS + "ellipse") is not None)
    lines = group.findall(NS + "text")
    assert len(lines) > 1 and "".join(line.text for line in lines) == name
    assert any(t.text.endswith("…") for t in root.iter(NS + "text"))
    assert "c" in root.find(NS + "path").get("d")


def test_file_output_and_render_modes(tmp_path, monkeypatch):
    monkeypatch.setattr("ucgen.render._has_plantuml_cli", lambda: False)
    puml = tmp_path / "example.puml"
    puml.write_text(PUML, encoding="utf-8")
    for mode in ["off", "png"]:
        assert render_plantuml(puml, mode) is None
        assert not puml.with_suffix(".svg").exists()
    for mode in ["auto", "svg"]:
        path = render_plantuml(puml, mode)
        assert path == puml.with_suffix(".svg")
        assert ET.parse(path).getroot().tag == NS + "svg"
    custom = tmp_path / "nested" / "diagram.svg"
    assert render_puml_file_to_svg(puml, custom, "Example") == custom
    assert ET.parse(custom).findtext(NS + "title") == "Example"


def test_plantuml_cli_preferred_if_available(tmp_path, monkeypatch):
    monkeypatch.setattr("ucgen.render._has_plantuml_cli", lambda: True)
    puml = tmp_path / "example.puml"
    puml.write_text(PUML, encoding="utf-8")

    def external(args, **kwargs):
        assert args == ["plantuml", "-tsvg", str(puml)]
        puml.with_suffix(".svg").write_text("external", encoding="utf-8")

    monkeypatch.setattr("ucgen.render.subprocess.run", external)
    assert render_plantuml(puml, "svg").read_text(encoding="utf-8") == "external"


def test_fresh_mock_report_and_cli(tmp_path, monkeypatch):
    monkeypatch.setattr("ucgen.render._has_plantuml_cli", lambda: False)
    monkeypatch.setenv("UCGEN_ASP_DUMP_DIR", "")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "run",
            "--req",
            str(ROOT / "examples/req_graph_editor.txt"),
            "--out",
            str(tmp_path),
            "--max-iters",
            "2",
            "--backend",
            "mock",
            "--no-interactive",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert ET.parse(tmp_path / "final_usecase.svg").getroot().tag == NS + "svg"
    result = runner.invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 0, result.exception
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "mock" in page and "100.0%" in page and "constraints.json" in page
    assert page.count('role="tabpanel"') == 4 and page.count('role="tab"') == 4
    assert 'class="plot"' in page and 'id="copy"' in page and "navigator.clipboard" in page
    assert "<script src=" not in page and "<link " not in page
    source = (tmp_path / "final_usecase.puml").read_text(encoding="utf-8")
    assert escape(source) in page
    output = tmp_path / "other" / "demo.html"
    result = runner.invoke(app, ["report", str(tmp_path), "--out", str(output)])
    assert result.exit_code == 0 and page == output.read_text(encoding="utf-8")


def test_qwen_report_includes_evidence_and_answers(tmp_path):
    root = BENCHMARKS / "experiment_01" / "out_qwen"
    page = generate_html_report(root, tmp_path / "qwen.html").read_text(encoding="utf-8")
    assert "Final UML Use Case Diagram" in page and "选择图形" in page
    assert "1 / 6 / 7" in page and "Converged" in page and "1.000" in page
    assert 'data-iteration="iter_4"' in page and page.count('data-decision="accept"') == 62
    assert "it1_qwen_1" in page and "Evidence" in page and "需求文本中出现该参与者" in page
    questions = json.loads((root / "iter_1/questions.json").read_text(encoding="utf-8"))
    answers = json.loads((root / "iter_1/answers.json").read_text(encoding="utf-8"))
    assert f"<td>{questions[0]['prompt']}</td><td>{answers['q1']}</td>" in page


def test_showcase_includes_all_lp_programs_and_decisions(tmp_path):
    root = BENCHMARKS / "asp_showcase"
    page = generate_html_report(root, tmp_path / "asp.html").read_text(encoding="utf-8")
    assert "61.1%" in page and "Not converged" in page and "0.300" in page
    assert 'id="iteration"' in page and 'id="decision"' in page
    assert [page.count(f'data-decision="{d}"') for d in ("accept", "reject", "unknown")] == [135, 7, 34]
    programs = list(root.rglob("*.lp"))
    assert len(programs) == 4
    for path in programs:
        assert path.relative_to(root).as_posix() in page
        assert escape(path.read_text(encoding="utf-8")) in page


def test_report_escapes_saved_content_and_supports_partial_runs(tmp_path):
    payload = "</pre><script>alert(1)</script>"
    (tmp_path / "report.json").write_text(json.dumps({"backend": payload, "constraints": {"value": payload}}))
    (tmp_path / "final_usecase.puml").write_text(f"actor {payload}\n")
    page = generate_html_report(tmp_path).read_text(encoding="utf-8")
    assert payload not in page and escape(payload) in page
    assert page.count("<script>") == 1 and "No iterations recorded" in page


def test_report_cli_rejects_empty_directory(tmp_path):
    result = CliRunner().invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 2
    assert not (tmp_path / "report.html").exists()
