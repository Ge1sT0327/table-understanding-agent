"""答案解析与判分。

表格问答的"对错"不能只做字符串相等：同一个答案可能有
``"410"`` / ``"410.0"`` / ``"410 万元"`` / ``"$410"`` 多种写法。
本模块把判分规则集中为一处，实验里禁止各自实现。

判分状态
--------
``em``        归一化后精确匹配
``numeric``   数值容差内匹配
``list``      多值集合相等
``empty``     模型没有给出可解析答案（**单列统计，不计入准确率分母**）
``mismatch``  答错
"""
from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["AnswerCheck", "check", "normalize_text", "extract_number",
           "split_list", "strip_boilerplate", "DEFAULT_NUM_TOL"]

DEFAULT_NUM_TOL = 0.01          # 相对误差 1%

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
_KEEP = re.compile(r"[^0-9a-z\u4e00-\u9fff.+\-%()$]+")
_NUM = re.compile(r"-?\(?\$?\d[\d,]*\.?\d*\)?%?")
_PAREN_NEG = re.compile(r"^\((.+)\)$")
# 模型常见的客套前缀，判分前先剥掉
_BOILER = re.compile(
    r"(the\s+answer\s+is|the\s+final\s+answer\s+is|answer\s*[:：]|"
    r"最终答案[是为：:]?|答案是?[:：]?)", re.I)


def strip_boilerplate(s: str) -> str:
    """剥掉"答案是 / The answer is"之类的前缀。"""
    s = s or ""
    m = _BOILER.search(s)
    return s[m.end():].strip() if m else s.strip()


def normalize_text(s: str) -> str:
    """小写、去冠词/标点、折叠空白、去首尾句点。中文标点一并去掉。"""
    if not s:
        return ""
    s = str(s).strip().lower()
    s = _ARTICLES.sub(" ", s)
    s = _KEEP.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(". ")


def extract_number(s: str) -> float | None:
    """抓取第一个数值；支持负数、千分位、货币符号、百分号与括号负数。"""
    if not s:
        return None
    m = _NUM.search(str(s).replace(" ", ""))
    if not m:
        return None
    t = m.group(0)
    t = _PAREN_NEG.sub(r"-\1", t)
    t = t.replace(",", "").replace("$", "").replace("%", "")
    try:
        return float(t)
    except ValueError:
        return None


def split_list(s: str) -> list[str]:
    """多值答案按 ``|`` / ``;`` / ``、`` 切分并归一化，用于集合比较。"""
    parts = re.split(r"[|;、]", str(s))
    return [normalize_text(p) for p in parts if normalize_text(p)]


@dataclass(frozen=True, slots=True)
class AnswerCheck:
    ok: bool
    status: str
    pred_norm: str
    gold_norm: str

    def __bool__(self) -> bool:
        return self.ok


def check(pred: str, gold: str, num_tol: float = DEFAULT_NUM_TOL) -> AnswerCheck:
    """判定一个预测是否正确。

    Parameters
    ----------
    pred, gold : str
        模型输出与标准答案。
    num_tol : float
        数值判定的**相对**误差阈值，默认 1%。
    """
    p_raw = strip_boilerplate(pred)
    g_raw = strip_boilerplate(gold)
    p_norm, g_norm = normalize_text(p_raw), normalize_text(g_raw)

    if not p_norm:
        return AnswerCheck(False, "empty", p_norm, g_norm)
    if p_norm == g_norm:
        return AnswerCheck(True, "em", p_norm, g_norm)

    # 数值容差
    pn, gn = extract_number(p_raw), extract_number(g_raw)
    if pn is not None and gn is not None:
        if gn == 0:
            ok = abs(pn) <= num_tol
        else:
            ok = abs(pn - gn) / abs(gn) <= num_tol
        if ok:
            return AnswerCheck(True, "numeric", p_norm, g_norm)

    # 多值集合
    pl, gl = split_list(p_raw), split_list(g_raw)
    if len(pl) > 1 or len(gl) > 1:
        if pl and gl and sorted(pl) == sorted(gl):
            return AnswerCheck(True, "list", p_norm, g_norm)

    return AnswerCheck(False, "mismatch", p_norm, g_norm)

