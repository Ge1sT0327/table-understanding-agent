"""四种序列化格式 —— 全部从同一个 :class:`~tabagent.grid.Grid` 渲染。

公平性契约
----------
1. 四种格式的**单元格文本完全一致**，只有结构标记不同；
2. 行列顺序一致；
3. 只能经由本模块的 ``render()`` 生成，禁止在实验脚本里手拼字符串。

任何改动都要通过 ``tests/test_serialize.py`` 里的不变量检查。
"""
from __future__ import annotations

import csv
import io
import json
from typing import Callable

from .grid import Grid

__all__ = [
    "render", "render_csv", "render_markdown", "render_html",
    "render_html_with_card", "structure_card", "FORMATS",
]


def render_csv(grid: Grid) -> str:
    """CSV：合并单元格 fill-forward 展开，多级表头压成复合列名。"""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(grid.column_names())
    w.writerows(grid.data_rows)
    return buf.getvalue().rstrip("\n")


def render_markdown(grid: Grid) -> str:
    """Markdown 管道表：与 CSV 相同的展开规则，仅标记不同。"""
    names = grid.column_names()

    def row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    lines = [row(names), "|" + "|".join(["---"] * len(names)) + "|"]
    lines.extend(row(r) for r in grid.data_rows)
    return "\n".join(lines)


def render_html(grid: Grid) -> str:
    """HTML：保留原生 rowspan/colspan 与表头层级。"""
    return grid.to_html()


def structure_card(grid: Grid) -> dict:
    """生成结构化元信息卡片（表头层级、合并区域、列类型）。"""
    names = grid.column_names()
    rows = grid.data_rows

    col_types: dict[str, str] = {}
    for j, name in enumerate(names):
        vals = [r[j] for r in rows if j < len(r) and r[j].strip()]
        col_types[name] = "number" if vals and all(
            _is_number(v) for v in vals) else "text"

    return {
        "caption": grid.caption,
        "n_header_rows": grid.header_depth,
        "n_data_rows": len(rows),
        "n_cols": grid.cols,
        "columns": names,
        "merged_regions": [
            {"r0": m.row, "c0": m.col, "row_span": m.row_span,
             "col_span": m.col_span, "value": m.value}
            for m in grid.merged
        ],
        "col_types": col_types,
    }


def render_html_with_card(grid: Grid) -> str:
    """HTML + 前置结构卡片：在不显著增加 token 的前提下补回结构显式度。"""
    card = json.dumps(structure_card(grid), ensure_ascii=False,
                      separators=(",", ":"))
    return f"<structure_card>{card}</structure_card>\n{grid.to_html()}"


def _is_number(text: str) -> bool:
    t = text.replace(",", "").replace("%", "").replace("$", "").strip()
    if t.startswith("(") and t.endswith(")"):      # (1,234) 表示负数
        t = "-" + t[1:-1]
    try:
        float(t)
        return True
    except ValueError:
        return False


FORMATS: dict[str, Callable[[Grid], str]] = {
    "csv": render_csv,
    "markdown": render_markdown,
    "html": render_html,
    "html+card": render_html_with_card,
}


def render(fmt: str, grid: Grid) -> str:
    """按名字渲染；名字非法时抛 ``KeyError`` 并给出可选值。"""
    try:
        fn = FORMATS[fmt]
    except KeyError:
        raise KeyError(f"未知格式 {fmt!r}，可选：{sorted(FORMATS)}") from None
    return fn(grid)
