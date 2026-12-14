"""Deterministic, dependency-free SVG layout for UCGen's UML subset."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from unicodedata import east_asian_width
from xml.sax.saxutils import escape

from .plantuml import parse_plantuml_usecase_diagram
from .types import DiagramIR, Relation

_TITLE = "UML Use Case Diagram"
_FONT = '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Segoe UI", sans-serif'
_INK = "#19344d"
_COLORS = {"assoc": "#485d71", "include": "#1665b7", "extend": "#b45309", "generalize": _INK}


def _width(text: str, size: int = 15) -> int:
    """Allow one em for wide glyphs and extra space for wide Latin capitals."""
    return ceil(
        size
        * sum(
            1.05 if east_asian_width(c) in "WF" or c in "MW@%" else 0.78 if c.isupper() else 0.65
            for c in text
        )
    )


def _lines(name: str, limit: int = 240) -> list[str]:
    lines = [""]
    for char in name:
        if _width(lines[-1] + char) > limit:
            lines.append("")
        lines[-1] += char
    return lines


def _text(x: float, y: float, value: str, size: int = 15, color: str = _INK, anchor: str = "middle") -> str:
    return (
        f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
        f'fill="{color}">{escape(value)}</text>'
    )


def _markers() -> str:
    parts = ["<defs>"]
    for kind in ("include", "extend", "generalize"):
        triangle = kind == "generalize"
        path = "M1 1 L11 6 L1 11 Z" if triangle else "M2 1 L11 6 L2 11"
        fill = "white" if triangle else "none"
        parts.append(
            f'<marker id="uc-{kind}" markerWidth="12" markerHeight="12" refX="11" refY="6" '
            f'orient="auto" markerUnits="userSpaceOnUse">'
            f'<path d="{path}" fill="{fill}" stroke="{_COLORS[kind]}" stroke-width="1.6"/></marker>'
        )
    return "".join(parts) + "</defs>"


def _edge(kind: str, path: str) -> str:
    style = ' stroke-dasharray="6 4"' if kind in ("include", "extend") else ""
    if kind != "assoc":
        style += f' marker-end="url(#uc-{kind})"'
    return f'<path d="{path}" stroke="{_COLORS[kind]}" stroke-width="1.6" fill="none"{style}/>'


def _pill(rel: Relation, x: float, y: float) -> str:
    label = f"<<{rel.kind}>>"
    if rel.kind == "extend" and rel.condition:
        cond = _lines(rel.condition, 86)[0]
        label += " " + cond + ("…" if cond != rel.condition else "")
    w = _width(label, 12) + 18
    fill = "#e5f2ff" if rel.kind == "include" else "#fff1d8"
    return (
        f"<g><title>{escape(rel.condition or label)}</title>"
        f'<rect x="{x - w / 2:g}" y="{y - 11:g}" width="{w}" height="22" rx="11" fill="{fill}"/>'
        + _text(x, y + 4, label, 12, _COLORS[rel.kind])
        + "</g>"
    )


@dataclass(frozen=True)
class _Node:
    x: int
    y: int
    rx: int
    ry: int

    def draw(self, name: str, actor: bool) -> str:
        x, y = self.x, self.y
        lines = _lines(name)
        if actor:
            shape = (
                f'<g transform="translate({x} {y})" stroke="{_INK}" stroke-width="2.4" '
                'stroke-linecap="round" fill="none"><circle cy="-22" r="9" fill="#e3f5f3"/>'
                '<path d="M0 -13 V9 M-18 -5 H18 M-15 27 L0 9 L15 27"/></g>'
            )
            top = y + 47
        else:
            shape = (
                f'<ellipse cx="{x}" cy="{y}" rx="{self.rx}" ry="{self.ry}" '
                'fill="white" stroke="#376688" stroke-width="1.6"/>'
            )
            top = y + 5 - (len(lines) - 1) * 10
        labels = "".join(_text(x, top + i * 20, line) for i, line in enumerate(lines))
        return f"<g><title>{escape(name)}</title>{shape}{labels}</g>"


def _columns(ir: DiagramIR) -> tuple[list[str], list[str]]:
    cases = ir.usecases | ({n for r in ir.relations for n in (r.src, r.dst)} - ir.actors)
    targets = {r.dst for r in ir.relations if r.kind != "assoc"} & cases
    primary = sorted(cases - targets)
    if not primary and targets:
        primary.append(min(targets))
        targets.remove(primary[0])
    if len(primary) > 6:
        # Overflow independent cases first, keeping related nodes on opposite sides.
        sources = {r.src for r in ir.relations if r.kind != "assoc"}
        primary.sort(key=lambda name: name not in sources)
        split = max(ceil(len(cases) / 2), 6 if targets else 0)
        targets.update(primary[split:])
        primary = primary[:split]
    # Place sources of a shared dependency next to each other.
    links = {r.src: r.dst for r in ir.relations if r.dst in targets and r.kind != "assoc"}
    primary.sort(key=lambda n: (links.get(n, ""), n))
    return primary, sorted(targets)


def _route(a: _Node, b: _Node, first: _Node, pitch: int, bend: int) -> tuple[str, float, float]:
    """Return a path and a label position. Use the gutter for same-tier edges."""
    if a.x == b.x:
        side = -1 if a.x < first.x else 1
        x = a.x + side * a.rx
        if a == b:
            # The showcase contains a self-include. Keep its arrow and label visible.
            x = a.x + side * round(a.rx * 0.8)
            dy = round(a.ry * 0.6)
            return (
                f"M{x} {a.y - dy} c{side * 142} -48 {side * 142} {2 * dy + 48} 0 {2 * dy}",
                x + side * 105,
                a.y,
            )
        outer = x + side * 108
        return (f"M{x} {a.y} C{outer} {a.y} {outer} {b.y} {x} {b.y}", x + side * 81, (a.y + b.y) / 2)

    left, right = sorted((a, b), key=lambda node: node.x)
    if left.x < first.x < right.x:
        # Route actor associations to the far tier through the nearest row gap.
        gap = first.y - pitch // 2
        offset = 1 if left.y > right.y else -1
        y = gap + round((right.y - gap + offset) / pitch) * pitch
        points = [(left.x + left.rx, left.y), (first.x - first.rx - 18, y)]
        if y == right.y:
            points.append((right.x - right.rx, y))
        else:
            pos = right.y + (right.ry if y > right.y else -right.ry)
            points.extend([(right.x, y), (right.x, pos)])
        if a == right:
            points.reverse()
        return "M" + " L".join(f"{x} {y}" for x, y in points), (first.x + right.x) / 2, y

    sign = 1 if b.x > a.x else -1
    start, end = a.x + sign * a.rx, b.x - sign * b.rx
    mid = (start + end) // 2
    return (
        f"M{start} {a.y} C{mid} {a.y + bend} {mid} {b.y + bend} {end} {b.y}",
        mid,
        (a.y + b.y) / 2 + 0.75 * bend,
    )


def render_diagram_svg(ir: DiagramIR, title: str = _TITLE) -> str:
    actors = sorted(ir.actors)
    primary, secondary = _columns(ir)
    lines = {n: _lines(n) for n in actors + primary + secondary}

    def widest(names: list[str]) -> int:
        return max((_width(line) for n in names for line in lines[n]), default=0)

    rows = max(len(primary), len(secondary), len(actors), 1)
    depth = max(map(len, lines.values()), default=1)
    ry = 28 + (depth - 1) * 14
    pitch = max(100 + (depth - 1) * 20, 2 * ry + 42)
    rx1, rx2 = (max(90, ceil(widest(col) * 0.62) + 20) for col in (primary, secondary))
    outer = set(secondary or primary)
    side_loops = any(r.src in outer and r.dst in outer for r in ir.relations)
    actor_links = any(r.src in ir.actors and r.dst in ir.actors for r in ir.relations)
    ax = max(76, widest(actors) // 2 + 22, 145 if actor_links else 0)
    boundary = ax * 2 + 38 if actors else 24
    first_x = boundary + rx1 + 36
    second_x = first_x + rx1 + 220 + rx2
    end = (second_x + rx2 if secondary else first_x + rx1) + (208 if side_loops else 36)
    width = max(620, end + 24, boundary + _width(title, 17) + 64)
    extra = (width - 24 - end) // 2
    first_x += extra
    second_x += extra
    actor_lines = max((len(lines[n]) for n in actors), default=1)
    height = rows * pitch + 140 + max(0, 47 + 20 * (actor_lines - 1) - pitch // 2)
    nodes = {}
    for col, x, rx in ((actors, ax, 18), (primary, first_x, rx1), (secondary, second_x, rx2)):
        for i, name in enumerate(col):
            y = 64 + ((rows - len(col) + 1) * pitch) // 2 + i * pitch
            nodes[name] = _Node(x, y, rx, ry)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" font-family=\'{_FONT}\'>',
        f"<title>{escape(title)}</title>",
        _markers(),
        '<rect width="100%" height="100%" fill="white" rx="16"/>',
        f'<rect x="{boundary}" y="16" width="{width - boundary - 24}" height="{height - 74}" '
        'rx="16" stroke="#c2d4df" stroke-width="1.5" fill="#f6fafc"/>',
        _text(boundary + 20, 46, title, 17, anchor="start"),
    ]
    labels = []
    first = nodes[primary[0]] if primary else _Node(first_x, 0, rx1, ry)
    # Some saved runs retain both include and extend for the same pair.
    pairs = Counter(frozenset((r.src, r.dst)) for r in ir.relations)
    seen = Counter()
    for rel in ir.relations:
        pair = frozenset((rel.src, rel.dst))
        bend = 22 * (2 * seen[pair] + 1 - pairs[pair])
        seen[pair] += 1
        path, x, y = _route(nodes[rel.src], nodes[rel.dst], first, pitch, bend)
        parts.append(_edge(rel.kind, path))
        if rel.kind in ("include", "extend"):
            while any(abs(x - px) < 165 and abs(y - py) < 24 for px, py, _ in labels):
                y += 25
            labels.append((x, y, _pill(rel, x, y)))
    parts.extend(pill for _, _, pill in labels)
    parts.extend(node.draw(name, name in ir.actors) for name, node in nodes.items())
    if not nodes:
        parts.append(_text(width / 2, height / 2, "No diagram elements", color="#526a7c"))
    y = height - 28
    for i, (kind, label) in enumerate(zip(_COLORS, ("Association", "Include", "Extend", "Generalization"))):
        x = width // 2 - 278 + i * 137
        parts.extend((_edge(kind, f"M{x} {y} h32"), _text(x + 42, y + 4, label, 12, anchor="start")))
    return "\n".join(parts) + "\n</svg>"


def render_puml_to_svg(puml_text: str, title: str = _TITLE) -> str:
    return render_diagram_svg(parse_plantuml_usecase_diagram(puml_text), title)


def render_puml_file_to_svg(puml_path: Path, out_svg: Path | None = None, title: str | None = None) -> Path:
    svg = render_puml_to_svg(puml_path.read_text(encoding="utf-8-sig"), title or _TITLE)
    output = out_svg or puml_path.with_suffix(".svg")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")
    return output
