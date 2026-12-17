"""tabagent —— 表格理解智能体实验包。

模块划分
--------
grid      : 表格网格模型（实验唯一真相源）、HTML 解析、结构分层判定
serialize : 四种序列化格式，全部由同一个 Grid 渲染
normalize : 答案解析与判分

快速开始
--------
>>> from tabagent import parse_html_table, render
>>> g = parse_html_table("<table><tr><th>a</th></tr><tr><td>1</td></tr></table>")
>>> g.structure_level()
'L1'
"""
from .grid import Grid, MergedRegion, clean_wikitable, parse_html_table
from .normalize import DEFAULT_NUM_TOL, AnswerCheck, check, normalize_text
from .serialize import FORMATS, render, structure_card

__version__ = "0.1.0"

__all__ = [
    "Grid", "MergedRegion", "parse_html_table", "clean_wikitable",
    "FORMATS", "render", "structure_card",
    "AnswerCheck", "check", "normalize_text", "DEFAULT_NUM_TOL",
    "__version__",
]
