"""契约测试：序列化公平性 + 判分规则。

这两组是实验有效性的**前提**，不是锦上添花：
* 四种格式若丢单元格文本，格式对比就变成"信息量对比"而不是"结构表达对比"；
* 判分规则若有歧义，准确率数字没有意义。

运行：python -m unittest discover -s tests -t tests -v
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tabagent.grid import parse_html_table  # noqa: E402
from tabagent.normalize import check, extract_number, normalize_text  # noqa: E402
from tabagent.serialize import (  # noqa: E402
    FORMATS, render, render_csv, render_html_with_card, structure_card,
)
from test_grid import SAMPLE_HTML  # noqa: E402


class TestSerializationContract(unittest.TestCase):
    """任何格式都不得丢失任何单元格文本，且行列结构一致。"""

    @classmethod
    def setUpClass(cls):
        cls.g = parse_html_table(SAMPLE_HTML)
        cls.texts = {v for row in cls.g.expanded() for v in row if v}

    def test_no_format_drops_cell_text(self):
        for name, fn in FORMATS.items():
            with self.subTest(fmt=name):
                out = fn(self.g)
                missing = {v for v in self.texts if v not in out}
                self.assertEqual(missing, set(), f"{name} 丢失了单元格文本")

    def test_row_and_column_counts_agree(self):
        reader = list(csv.reader(io.StringIO(render_csv(self.g))))
        header, body = reader[0], reader[1:]
        self.assertEqual(len(header), self.g.cols)
        self.assertEqual(len(body), len(self.g.data_rows))
        self.assertEqual(header, self.g.column_names())

        md = FORMATS["markdown"](self.g).splitlines()
        self.assertEqual(len(md), len(self.g.data_rows) + 2)   # 表头 + 分隔线
        self.assertEqual(md[0].count("|") - 1, self.g.cols)

    def test_html_roundtrip_is_grid(self):
        self.assertEqual(self.g, parse_html_table(FORMATS["html"](self.g)))

    def test_cost_ordering(self):
        n = {k: len(FORMATS[k](self.g)) for k in ("csv", "markdown", "html")}
        self.assertLess(n["csv"], n["markdown"])
        self.assertLess(n["markdown"], n["html"])

    def test_unknown_format_raises(self):
        with self.assertRaises(KeyError):
            render("excel", self.g)


class TestStructureCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = parse_html_table(SAMPLE_HTML)
        cls.card = structure_card(cls.g)

    def test_card_fields(self):
        c = self.card
        self.assertEqual(c["n_cols"], 6)
        self.assertEqual(c["n_data_rows"], 3)
        self.assertEqual(c["n_header_rows"], 2)
        self.assertEqual(len(c["merged_regions"]), 5)
        self.assertEqual(c["columns"], self.g.column_names())

    def test_col_types_inferred(self):
        self.assertEqual(self.card["col_types"]["2023_收入"], "number")
        self.assertEqual(self.card["col_types"]["大区"], "text")

    def test_embedded_json_is_parseable(self):
        out = render_html_with_card(self.g)
        m = re.search(r"<structure_card>(.*?)</structure_card>", out, re.S)
        self.assertIsNotNone(m)
        self.assertEqual(json.loads(m.group(1)), self.card)


class TestNormalize(unittest.TestCase):
    def test_em_with_boilerplate(self):
        for pred in ("410", "答案是 410", "The answer is 410.",
                     "最终答案：410"):
            with self.subTest(pred=pred):
                self.assertTrue(check(pred, "410").ok)

    def test_numeric_tolerance(self):
        self.assertEqual(check("410.0", "410").status, "numeric")
        self.assertEqual(check("410 万元", "410").status, "numeric")
        self.assertEqual(check("(1,234)", "-1234").status, "numeric")
        self.assertFalse(check("420", "410").ok)

    def test_zero_gold(self):
        self.assertTrue(check("0", "0").ok)
        self.assertTrue(check("0.001", "0").ok)     # 绝对容差兜底

    def test_empty_is_parse_fail_not_wrong(self):
        r = check("", "410")
        self.assertFalse(r.ok)
        self.assertEqual(r.status, "empty")

    def test_list_answer(self):
        self.assertTrue(check("a|b|c", "a|b|c").ok)
        self.assertEqual(check("b、a、c", "a|b|c").ok, True)

    def test_extract_number(self):
        self.assertEqual(extract_number("$1,234.5"), 1234.5)
        self.assertEqual(extract_number("no number here"), None)
        self.assertEqual(extract_number("增长 12.5%"), 12.5)

    def test_normalize_text_strips_articles_and_punct(self):
        self.assertEqual(normalize_text("The  Big  Table!"), "big table")


if __name__ == "__main__":
    unittest.main(verbosity=2)
