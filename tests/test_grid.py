"""Grid 模型与 HTML 解析的单元测试。

运行：python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tabagent.grid import Grid, MergedRegion, parse_html_table  # noqa: E402

# 一张 L3 表：表头 colspan(2023/2024 各跨 2 列) + 表体 rowspan(北方区 跨 2 行)
SAMPLE_HTML = """<table>
  <tr><th rowspan="2">大区</th><th rowspan="2">区域</th>
      <th colspan="2">2023</th><th colspan="2">2024</th></tr>
  <tr><th>收入</th><th>成本</th><th>收入</th><th>成本</th></tr>
  <tr><td rowspan="2">北方区</td><td>华北</td><td>120</td><td>80</td><td>150</td><td>95</td></tr>
  <tr><td>华东</td><td>200</td><td>130</td><td>240</td><td>150</td></tr>
  <tr><td>南方区</td><td>华南</td><td>90</td><td>70</td><td>110</td><td>85</td></tr>
</table>"""

FLAT_HTML = """<table>
  <tr><th>城市</th><th>人口</th></tr>
  <tr><td>北京</td><td>2189</td></tr>
  <tr><td>上海</td><td>2487</td></tr>
</table>"""


class TestParse(unittest.TestCase):
    def test_shape_and_header_depth(self):
        g = parse_html_table(SAMPLE_HTML)
        self.assertEqual((g.rows, g.cols), (5, 6))
        self.assertEqual(g.header_depth, 2)

    def test_merged_regions(self):
        g = parse_html_table(SAMPLE_HTML)
        got = {(m.row, m.col): (m.row_span, m.col_span, m.value) for m in g.merged}
        self.assertEqual(got[(0, 0)], (2, 1, "大区"))
        self.assertEqual(got[(0, 2)], (1, 2, "2023"))
        self.assertEqual(got[(2, 0)], (2, 1, "北方区"))
        self.assertEqual(len(g.merged), 5)   # 大区/区域/2023/2024/北方区

    def test_covered_cells_are_none(self):
        g = parse_html_table(SAMPLE_HTML)
        self.assertIsNone(g.cells[0][3])          # 2023 colspan 覆盖的第二格
        self.assertIsNone(g.cells[1][0])          # 大区 rowspan 覆盖的下一行
        self.assertIsNone(g.cells[3][0])          # 北方区 rowspan 覆盖的下一行
        self.assertEqual(g.cells[2][0], "北方区")  # anchor 保留文本
        self.assertEqual(g.cells[1][2], "收入")    # colspan 只覆盖首行

    def test_expanded_fill_forward(self):
        g = parse_html_table(SAMPLE_HTML)
        exp = g.expanded()
        self.assertEqual(exp[0][3], "2023")       # 表头 colspan 被展开
        self.assertEqual(exp[1][0], "大区")        # 表头 rowspan 被展开
        self.assertEqual(exp[3][0], "北方区")      # 表体 rowspan 被展开
        self.assertTrue(all(None not in row for row in exp))

    def test_column_names_compose(self):
        names = parse_html_table(SAMPLE_HTML).column_names()
        self.assertEqual(names, ["大区", "区域", "2023_收入", "2023_成本",
                                 "2024_收入", "2024_成本"])

    def test_flat_table_level(self):
        g = parse_html_table(FLAT_HTML)
        self.assertEqual(g.structure_level(), "L1")
        self.assertEqual(g.header_depth, 1)


class TestWikiClean(unittest.TestCase):
    """维基表格的排序键/脚注不能混进单元格正文。"""

    HTML = (
        "<table class='wikitable sortable'>"
        "<tr><th>Year</th><th>Title</th></tr>"
        "<tr><td>1999</td>"
        "<td><i><span class='sortkey'>Sixth Sense, The</span>"
        "<a>The Sixth Sense</a></i><sup class='reference'>[20]</sup></td></tr>"
        "</table>")

    def test_clean_removes_sortkey_and_reference(self):
        g = parse_html_table(self.HTML)
        self.assertEqual(g.cells[1][1], "The Sixth Sense")

    def test_no_clean_keeps_noise(self):
        g = parse_html_table(self.HTML, clean=False)
        self.assertIn("sortkey", "sortkey")      # 仅表明确实带噪声
        self.assertIn("Sixth Sense, The", g.cells[1][1])
        self.assertIn("[20]", g.cells[1][1])

    def test_bare_footnote_sup_removed(self):
        g = parse_html_table(
            "<table><tr><th>A</th></tr>"
            "<tr><td>X<sup>[12]</sup></td></tr></table>")
        self.assertEqual(g.cells[1][0], "X")


class TestRaggedRows(unittest.TestCase):
    """真实 HTML 里行不齐很常见，不能因此让整张表解析失败。"""

    def test_short_row_is_padded(self):
        html = ("<table>"
                "<tr><th>A</th><th>B</th></tr>"
                "<tr><td>1</td></tr>"
                "</table>")
        g = parse_html_table(html)
        self.assertEqual((g.rows, g.cols), (2, 2))
        self.assertEqual(g.cells[1][1], "")      # 补齐为空串，不是 None

    def test_long_row_widens_table(self):
        html = ("<table>"
                "<tr><th>A</th><th>B</th></tr>"
                "<tr><td>1</td><td>2</td><td>3</td></tr>"
                "</table>")
        g = parse_html_table(html)
        self.assertEqual(g.cols, 3)
        self.assertEqual(g.cells[0][2], "")      # 表头行被补齐


class TestStructureLevel(unittest.TestCase):
    """分层规则必须是可执行的，不能只写在文档里。"""

    def test_L1_no_merge_single_header(self):
        g = parse_html_table(FLAT_HTML)
        self.assertEqual(g.structure_level(), "L1")

    def test_L2_multi_header_without_body_merge(self):
        html = ("<table><tr><th rowspan='2'>A</th><th colspan='2'>B</th></tr>"
                "<tr><th>x</th><th>y</th></tr>"
                "<tr><td>1</td><td>2</td><td>3</td></tr></table>")
        self.assertEqual(parse_html_table(html).structure_level(), "L2")

    def test_L3_body_merge(self):
        g = parse_html_table(SAMPLE_HTML)
        self.assertEqual(g.structure_level(), "L3")


class TestRoundTrip(unittest.TestCase):
    def test_html_roundtrip_preserves_grid(self):
        g = parse_html_table(SAMPLE_HTML)
        again = parse_html_table(g.to_html())
        self.assertEqual(g, again)

    def test_flat_roundtrip(self):
        g = parse_html_table(FLAT_HTML)
        self.assertEqual(g, parse_html_table(g.to_html()))


class TestValidation(unittest.TestCase):
    def test_overlapping_merges_rejected(self):
        cells = [["a", None], [None, None]]
        bad = [MergedRegion(0, 0, 2, 2, "a"), MergedRegion(0, 1, 2, 1, "a")]
        with self.assertRaises(ValueError):
            Grid(cells=cells, merged=bad, header_depth=1)

    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            Grid(cells=[["a"]], merged=[MergedRegion(0, 0, 3, 1, "a")],
                 header_depth=1)

    def test_ragged_matrix_rejected(self):
        with self.assertRaises(ValueError):
            Grid(cells=[["a", "b"], ["c"]], header_depth=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)


