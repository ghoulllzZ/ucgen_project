import pytest

from ucgen.plantuml import normalize_usecase_plantuml, parse_plantuml_usecase_diagram
from ucgen.types import PlantUMLParseError


def test_inline_declarations_hoisted_once_before_first_reference():
    raw = """@startuml
"编辑 图形" as A ..> "选择图形" as B : include
A ..> "选择图形" as B : extend condition=拖动
@enduml
"""
    fixed, fixes = normalize_usecase_plantuml(raw)
    assert fixed.splitlines()[1:3] == ['usecase "编辑 图形" as A', 'usecase "选择图形" as B']
    assert fixed.count("as B") == 1
    assert "A ..> B : <<include>>" in fixed and "A ..> B : <<extend>> condition=拖动" in fixed
    assert len(fixes) == 4
    assert normalize_usecase_plantuml(fixed) == (fixed, [])
    ir = parse_plantuml_usecase_diagram(raw)
    assert ir.alias_to_name == {"A": "编辑 图形", "B": "选择图形"}
    assert ir.relations[0].dst == "选择图形"


@pytest.mark.parametrize("kind", ["include", "extend"])
def test_bare_label_normalized_without_inline_declarations(kind):
    raw = f"(Start) as A\n(Stop) as B\nA ..> B : {kind.upper()}\n"
    fixed, fixes = normalize_usecase_plantuml(raw)
    assert fixes and fixed.endswith(f"A ..> B : <<{kind}>>\n")
    assert parse_plantuml_usecase_diagram(raw).relations[0].kind == kind


def test_comment_metadata_scoped_to_next_relation():
    raw = """(Resize) as A
(Scale) as B
' 因果说明：锁定比例
' 触发条件：按住Shift；扩展点：拖动控制点
B ..> A : <<extend>>
A ..> B : <<include>>
"""
    first, second = parse_plantuml_usecase_diagram(raw, {"model": "mock"}).relations
    assert "锁定比例" in first.justification
    assert (first.condition, first.extension_point) == ("按住Shift", "拖动控制点")
    assert first.line_no == 5 and first.provenance == {"model": "mock"}
    assert not (second.justification or second.condition or second.extension_point)


def test_label_condition_takes_priority_over_comments():
    (rel,) = parse_plantuml_usecase_diagram(
        "' condition=old\n' extension_point=review\nB ..> A : extend condition=new"
    ).relations
    assert (rel.condition, rel.extension_point) == ("new", "review")


def test_error_identifies_bad_source_line():
    with pytest.raises(PlantUMLParseError, match="line 3") as error:
        parse_plantuml_usecase_diagram('@startuml\nactor User\nusecase "Bad\n@enduml')
    assert error.value.line_no == 3
    assert error.value.line == 'usecase "Bad'


def test_generalization_always_points_to_parent():
    for text in ["Parent <|-- Child", "Child --|> Parent"]:
        (rel,) = parse_plantuml_usecase_diagram(text).relations
        assert (rel.src, rel.kind, rel.dst) == ("Child", "generalize", "Parent")
