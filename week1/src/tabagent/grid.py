"""表格网格模型：实验的唯一真相源。

设计约束（来自实验方案）
--------------------------
四种序列化格式必须从**同一个 Grid 对象**渲染，否则格式对比不成立。
因此本模块只做两件事：
1. 把 HTML 表格解析成 ``Grid``（含合并区域）；
2. 把 ``Grid`` 渲染回 HTML（用于 round-trip 校验）。

CSV / Markdown / 结构卡片等"派生表示"放在 :mod:`tabagent.serialize`。

术语
----
anchor      合并区域左上角的那个单元格，是唯一持有文本的格子
covered     被合并区域覆盖的其余格子，``cells[r][c] is None``
expanded    按合并区域 fill-forward 展开后的稠密矩阵
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator, Sequence

__all__ = ["MergedRegion", "Grid", "parse_html_table", "clean_wikitable"]

_WS = re.compile(r"\s+")

# 维基表格里"不是正文"的元素：排序键、脚注角标、编辑链接等。
# 不清洗的话模型会把 ``Sixth Sense, The``（sortkey）和 ``[20]``（脚注）
# 当成单元格内容，这些噪声与"结构理解"无关，会污染所有格式的对比。
_DROP_TAGS = frozenset({"style", "script"})
_DROP_CLASSES = frozenset({"sortkey", "sorttext", "reference", "noprint",
                           "mw-editsection", "metadata", "navbar"})
_FOOTNOTE = re.compile(r"^\s*[\[(]\s*\d+\s*[\])]\s*$")


def _drop_element(el) -> None:
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def clean_wikitable(table) -> int:
    """就地剔除维基表格的噪声元素，返回删除个数。

    规则（与 WTQ 官方 ``table-to-csv.py`` 的 ``remove_hidden`` 对齐）：
    ``<style>/<script>``、``class`` 命中排序键/脚注/编辑链接的元素、
    以及文本形如 ``[12]`` 的 ``<sup>``。
    """
    removed = 0
    for el in list(table.iter()):
        if not isinstance(el.tag, str):
            continue            # 跳过注释节点
        if el is table:
            continue
        if el.tag in _DROP_TAGS:
            _drop_element(el); removed += 1; continue
        cls = set((el.get("class") or "").split())
        if cls & _DROP_CLASSES:
            _drop_element(el); removed += 1; continue
        if el.tag == "sup" and _FOOTNOTE.match("".join(el.itertext())):
            _drop_element(el); removed += 1
    return removed


def _clean(text: str) -> str:
    """折叠空白并去掉零宽字符；表格文本里的换行一律视为空格。"""
    if text is None:
        return ""
    text = text.replace("\u200b", "").replace("\xa0", " ")
    return _WS.sub(" ", text).strip()


@dataclass(frozen=True, slots=True)
class MergedRegion:
    """一个合并区域。``row_span``/``col_span`` 均为 1 表示不合并。"""

    row: int
    col: int
    row_span: int
    col_span: int
    value: str

    def cells(self) -> Iterator[tuple[int, int]]:
        for dr in range(self.row_span):
            for dc in range(self.col_span):
                yield self.row + dr, self.col + dc

    @property
    def is_merged(self) -> bool:
        return self.row_span > 1 or self.col_span > 1


@dataclass
class Grid:
    """一张表的网格表示。

    Attributes
    ----------
    cells
        ``rows × cols`` 的文本矩阵；被覆盖的格为 ``None``。
    merged
        合并区域列表（只含真正跨行/跨列的；单格区域不入列）。
    header_depth
        表头行数。1 表示单行表头，>=2 表示多级表头。
    caption
        表题，可为空。
    """

    cells: list[list[str | None]]
    merged: list[MergedRegion] = field(default_factory=list)
    header_depth: int = 1
    caption: str = ""

    # ---------------------------------------------------------------- 构造
    def __post_init__(self) -> None:
        if not self.cells or not self.cells[0]:
            raise ValueError("Grid 不能为空")
        self.rows = len(self.cells)
        self.cols = len(self.cells[0])
        if any(len(row) != self.cols for row in self.cells):
            raise ValueError("Grid 各行列数不一致")
        if not 1 <= self.header_depth <= self.rows:
            raise ValueError(f"header_depth={self.header_depth} 越界（rows={self.rows}）")
        self._span_at = {(m.row, m.col): (m.row_span, m.col_span) for m in self.merged}
        self.validate()

    @classmethod
    def from_matrix(
        cls,
        matrix: Sequence[Sequence[str]],
        merged: Sequence[MergedRegion] = (),
        header_depth: int = 1,
        caption: str = "",
    ) -> "Grid":
        """从稠密矩阵构造：有合并区域时，按 anchor 规则把覆盖格置为 None。"""
        cells: list[list[str | None]] = [
            [_clean(v) for v in row] for row in matrix
        ]
        for m in merged:
            for r, c in m.cells():
                if (r, c) != (m.row, m.col):
                    cells[r][c] = None
            cells[m.row][m.col] = m.value
        return cls(cells=cells, merged=list(merged), header_depth=header_depth,
                   caption=_clean(caption))

    # ---------------------------------------------------------------- 校验
    def validate(self) -> None:
        """检查合并区域：越界、重叠、anchor 无文本。"""
        occupied: dict[tuple[int, int], tuple[int, int]] = {}
        for m in self.merged:
            if m.row < 0 or m.col < 0:
                raise ValueError(f"合并区域越界：{m}")
            if m.row + m.row_span > self.rows or m.col + m.col_span > self.cols:
                raise ValueError(f"合并区域越界：{m}")
            for pos in m.cells():
                if pos in occupied:
                    raise ValueError(f"合并区域重叠：{m} 与 {occupied[pos]}")
                occupied[pos] = (m.row, m.col)
            if m.value != _clean(self.cells[m.row][m.col] or ""):
                raise ValueError(f"合并 anchor 文本与 value 不一致：{m}")
        for r in range(self.rows):
            for c in range(self.cols):
                is_anchor = (r, c) in self._span_at
                is_covered = (r, c) in occupied and occupied[(r, c)] != (r, c)
                if is_covered and self.cells[r][c] is not None:
                    raise ValueError(f"被覆盖格 ({r},{c}) 应为 None")
                if not is_covered and not is_anchor and self.cells[r][c] is None:
                    raise ValueError(f"非合并格 ({r},{c}) 不应为 None")

    # ---------------------------------------------------------------- 查询
    def span_at(self, r: int, c: int) -> tuple[int, int]:
        return self._span_at.get((r, c), (1, 1))

    def expanded(self) -> list[list[str]]:
        """fill-forward 展开：每个格都拿到其所属合并区域的文本。"""
        out = [[("" if v is None else v) for v in row] for row in self.cells]
        for m in self.merged:
            for r, c in m.cells():
                out[r][c] = m.value
        return out

    @property
    def data_rows(self) -> list[list[str]]:
        return self.expanded()[self.header_depth:]

    @property
    def max_data_span(self) -> int:
        """数据区（表头以下）出现的最大跨度。"""
        spans = [max(m.row_span, m.col_span) for m in self.merged
                 if m.row >= self.header_depth]
        return max(spans, default=1)

    @property
    def has_any_merge(self) -> bool:
        return any(m.is_merged for m in self.merged)

    def column_names(self, sep: str = "_") -> list[str]:
        """为扁平格式生成复合列名，如 ``2023_收入``。

        分隔符默认 ``_``：不能用 ``|``（会破坏 Markdown 表格）或 ``,``（会破坏 CSV）。\n        表头路径上相邻重复的段落会被折叠，避免 ``大区_大区`` 这种冗余。
        """
        exp = self.expanded()
        names: list[str] = []
        for c in range(self.cols):
            parts: list[str] = []
            for r in range(self.header_depth):
                v = exp[r][c]
                if v and (not parts or parts[-1] != v):
                    parts.append(v)
            names.append(sep.join(parts) if parts else f"col{c}")
        return names

    def structure_level(self) -> str:
        """按方案给出的可执行规则判定结构复杂度档位。

        L1 平表       : 无任何合并，且表头只有 1 行
        L3 复杂表     : 数据区存在跨行或跨列
        L2 多级表头   : 其余情况（表头 >=2 行，或仅表头有合并）
        """
        if self.max_data_span >= 2:
            return "L3"
        if not self.has_any_merge and self.header_depth == 1:
            return "L1"
        return "L2"

    # ---------------------------------------------------------------- 渲染
    def to_html(self) -> str:
        """渲染回 HTML，保留 rowspan/colspan 与表头/表体区分。"""
        from html import escape

        out = ["<table>"]
        for r in range(self.rows):
            tds: list[str] = []
            tag = "th" if r < self.header_depth else "td"
            for c in range(self.cols):
                if self.cells[r][c] is None:      # 被覆盖，不输出
                    continue
                rs, cs = self.span_at(r, c)
                attrs = ""
                if rs > 1:
                    attrs += f' rowspan="{rs}"'
                if cs > 1:
                    attrs += f' colspan="{cs}"'
                tds.append(f"<{tag}{attrs}>{escape(self.cells[r][c] or '')}</{tag}>")
            out.append("  <tr>" + "".join(tds) + "</tr>")
        out.append("</table>")
        return "\n".join(out)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        return (
            self.cells == other.cells
            and self.merged == other.merged
            and self.header_depth == other.header_depth
            and self.caption == other.caption
        )

    def __repr__(self) -> str:
        return (f"Grid(rows={self.rows}, cols={self.cols}, "
                f"header_depth={self.header_depth}, merged={len(self.merged)}, "
                f"level={self.structure_level()})")


def _cell_text(el) -> str:
    return _clean(" ".join(el.itertext()))


def parse_html_table(html: str, header_depth: int | None = None,
                     caption: str = "", clean: bool = True) -> Grid:
    """把 HTML 表格解析成 :class:`Grid`。

    行为约定
    --------
    * 取文档中**第一张** ``<table>``；找不到抛 ``ValueError``。
    * ``rowspan`` / ``colspan`` 缺省或非法时按 1 处理，并夹到表格范围内。
    * ``header_depth`` 为 None 时，按"开头连续整行都是 th"推断。
    * ``clean=True`` 时先剔除维基噪声（排序键、脚注角标、编辑链接）。
    """
    try:
        from lxml import etree
    except ImportError as e:  # pragma: no cover
        # 不要把原始错误吞掉：lxml 装了但 etree 加载失败（缺 libxml2、
        # 被同名目录遮蔽、wheel 损坏）时，原始信息才是关键线索。
        raise ImportError(
            f"lxml.etree 导入失败（pip install --force-reinstall lxml）。"
            f"原始错误：{type(e).__name__}: {e}") from e

    # 必须显式声明 utf-8：lxml 的 HTMLParser 默认按 latin-1 解码，
    # 不声明会把中文变成乱码（往返解析也就不相等了）。
    parser = etree.HTMLParser(recover=True, encoding="utf-8")
    root = etree.fromstring(html.encode("utf-8"), parser)
    if root is None:
        raise ValueError("HTML 解析失败")
    table = root.find(".//table")
    if table is None:
        raise ValueError("HTML 中没有 <table>")
    if clean:
        clean_wikitable(table)

    occ: dict[tuple[int, int], tuple[str, tuple[int, int]]] = {}
    merged: list[MergedRegion] = []
    th_row_flags: list[bool] = []

    for r, tr in enumerate(table.iter("tr")):
        kids = [el for el in tr if el.tag in ("td", "th")]
        if not kids:
            continue
        th_row_flags.append(all(el.tag == "th" for el in kids))
        c = 0
        for el in kids:
            while (r, c) in occ:
                c += 1
            rs = _to_int(el.get("rowspan"), 1)
            cs = _to_int(el.get("colspan"), 1)
            text = _cell_text(el)
            for dr in range(rs):
                for dc in range(cs):
                    occ[(r + dr, c + dc)] = (text, (r, c))
            if rs > 1 or cs > 1:
                merged.append(MergedRegion(r, c, rs, cs, text))
            c += cs

    if not occ:
        raise ValueError("HTML 表格没有单元格")
    n_rows = max(r for r, _ in occ) + 1
    n_cols = max(c for _, c in occ) + 1

    cells: list[list[str | None]] = [[None] * n_cols for _ in range(n_rows)]
    for (r, c), (text, anchor) in occ.items():
        cells[r][c] = text if (r, c) == anchor else None

    # 行不齐补齐：真实 HTML 里某些行少几个 <td> 很常见（手工编辑、被 parser 吞掉）。
    # 这些位置不属于任何合并区域，补空串而不是让整张表解析失败。
    covered = {pos for m in merged for pos in m.cells()}
    for r in range(n_rows):
        for c in range(n_cols):
            if cells[r][c] is None and (r, c) not in covered:
                cells[r][c] = ""

    if header_depth is None:
        depth = 0
        for flag in th_row_flags:
            if not flag:
                break
            depth += 1
        header_depth = max(1, min(depth, n_rows))

    return Grid(cells=cells, merged=merged, header_depth=header_depth,
                caption=_clean(caption))


def _to_int(v: str | None, default: int) -> int:
    try:
        n = int(str(v).strip())
    except (TypeError, ValueError):
        return default
    return n if n >= 1 else default
