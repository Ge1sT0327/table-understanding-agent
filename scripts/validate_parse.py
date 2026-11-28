#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真实 WTQ 表格的解析鲁棒性验证（纯 CPU，无需 GPU）。

⚠️ 重要认知修正
---------------
WTQ 官方的 ``.tsv`` **不是原始表格**，而是经过有损归一化的派生文件
（见其 ``table-to-csv.py``：``remove_empty_columns`` 删≤1非空格列、
``merge_similar_columns`` 合并相邻等价列、``merge_header_rows`` 把多级
表头压成一行、``remove_hidden`` 去隐藏文本）。而且它把 ``<br>`` 处理成了
字面 ``\\n``，导致 ``Voice<br>Episode`` 变成 ``Voice nepisode`` —— 是它错。

因此本脚本**不再用 TSV 判定对错**，只把它当"宽松参考"。
真正要回答的是三件事：

1. 解析成功率（不崩）
2. 忠实性自检（Grid 内部一致 + HTML 往返一致）
3. **结构分布**（L1/L2/L3、合并表占比）—— 这个数字直接决定实验设计

用法
----
    python scripts/validate_parse.py --limit 200
    python scripts/validate_parse.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys
import traceback
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tabagent.grid import parse_html_table             # noqa: E402
from tabagent.normalize import normalize_text          # noqa: E402
from tabagent.serialize import render                  # noqa: E402

CANDIDATES = [
    "/root/autodl-tmp/data/WikiTableQuestions",
    str(_ROOT / "data" / "WikiTableQuestions"),
    str(Path.home() / "autodl-tmp/data/WikiTableQuestions"),
]
EXPECTED_TABLES = 2108          # WTQ 官方表数，用于发现重复克隆


def find_data_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            sys.exit(f"数据目录不存在：{p}")
        return p
    for c in CANDIDATES:
        if Path(c).is_dir():
            return Path(c)
    sys.exit("找不到 WTQ 数据目录，用 --data-root 指定，"
             "或按 README 下载到 /root/autodl-tmp/data/WikiTableQuestions")


def read_tsv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.reader(f, delimiter="\t")]


def loose_tsv_diff(grid, tsv: list[list[str]]) -> dict:
    """只做宽松比对：行列数差值 + 双方都非空且不相等格子的比例。

    WTQ 删空列会让列数差 1、``<br>`` 处理会让个别文本不同，这些都不是我们的错。
    """
    n_cols = max((len(r) for r in tsv), default=0)
    out = {"tsv_rows": len(tsv) - 1, "tsv_cols": n_cols,
           "d_rows": len(grid.data_rows) - (len(tsv) - 1),
           "d_cols": grid.cols - n_cols}
    same = diff = 0
    exp = grid.data_rows
    for i in range(min(len(exp), len(tsv) - 1)):
        for j in range(min(grid.cols, n_cols)):
            a = normalize_text(exp[i][j] if j < len(exp[i]) else "")
            b = normalize_text(tsv[i + 1][j] if j < len(tsv[i + 1]) else "")
            if not a or not b:
                continue
            if a == b:
                same += 1
            else:
                diff += 1
    out["cell_conflict"] = diff / (same + diff) if (same + diff) else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=0, help="0 = 全量")
    ap.add_argument("--out", default="results/parse_validation.jsonl")
    ap.add_argument("--show-fail", type=int, default=5)
    ap.add_argument("--no-clean", action="store_true",
                    help="关闭维基噪声清洗（默认开启）")
    args = ap.parse_args()

    root = find_data_root(args.data_root)
    # 只取官方布局：csv/<id>-csv/<n>.html，且必须存在同名 .tsv
    pairs = sorted(p for p in root.rglob("csv/*-csv/*.html")
                   if p.with_suffix(".tsv").exists())
    skipped = len(list(root.rglob("*.html"))) - len(pairs)
    if args.limit:
        pairs = pairs[: args.limit]

    print("=" * 66)
    print(f"数据目录      : {root}")
    print(f"有 TSV 的表   : {len(pairs)}  （WTQ 官方应为 {EXPECTED_TABLES}）")
    print(f"跳过的 HTML   : {skipped}  （非 csv/<id>-csv/ 布局或无配对 TSV）")
    if len(pairs) > EXPECTED_TABLES * 1.2:
        print("  ⚠ 匹配数远超官方表数，数据目录里可能有多份重复克隆，"
              "建议核对后只保留一份")
    print("=" * 66)

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x

    verdict = Counter()
    levels = Counter()
    merged_n = 0
    multihdr_n = 0
    shape = []
    cost = {"csv": [], "markdown": [], "html": []}
    conflicts = []
    fails = []
    clean = not args.no_clean

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fh = open(args.out, "w", encoding="utf-8")

    for path in tqdm(pairs, desc="解析"):
        rec = {"file": str(path.relative_to(root))}
        try:
            g = parse_html_table(
                path.read_text(encoding="utf-8", errors="replace"), clean=clean)
            # 忠实性自检：HTML 往返必须回到同一 Grid
            if parse_html_table(g.to_html(), clean=False) != g:
                verdict["roundtrip_fail"] += 1
                rec["verdict"] = "roundtrip_fail"
                fails.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
        except Exception as e:                        # noqa: BLE001
            verdict["parse_error"] += 1
            rec.update(verdict="parse_error",
                       reason=f"{type(e).__name__}: {e}"[:200],
                       traceback=traceback.format_exc()[-400:])
            fails.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        verdict["parsed"] += 1
        lv = g.structure_level()
        levels[lv] += 1
        if g.merged:
            merged_n += 1
        if g.header_depth >= 2:
            multihdr_n += 1
        shape.append((g.rows, g.cols))
        for k in cost:
            cost[k].append(len(render(k, g)))

        d = loose_tsv_diff(g, read_tsv(path.with_suffix(".tsv")))
        conflicts.append(d["cell_conflict"])
        rec.update(verdict="parsed", rows=g.rows, cols=g.cols,
                   header_depth=g.header_depth, n_merged=len(g.merged),
                   level=lv, **{k: round(v, 4) if isinstance(v, float) else v
                                for k, v in d.items()})
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fh.close()

    if not pairs:
        sys.exit("没有匹配到 csv/<id>-csv/<n>.html + 同名 .tsv 的文件对，"
                 "请确认 --data-root 指向 WikiTableQuestions 仓库根目录")

    n = max(1, len(pairs))
    print("\n【1】解析成功率")
    print(f"  成功        {verdict['parsed']:>6}  {verdict['parsed']/n:7.2%}")
    print(f"  抛异常      {verdict['parse_error']:>6}  {verdict['parse_error']/n:7.2%}")
    print(f"  往返不一致  {verdict['roundtrip_fail']:>6}  {verdict['roundtrip_fail']/n:7.2%}")

    ok = verdict["parsed"]
    print("\n【2】结构分布（核心产出，决定实验设计）")
    for k in ("L1", "L2", "L3"):
        print(f"  {k:<4}{levels.get(k, 0):>6}  {levels.get(k, 0)/max(1,ok):7.2%}")
    print(f"  含合并单元格的表  {merged_n:>5}  {merged_n/max(1,ok):7.2%}")
    print(f"  多级表头(≥2行)    {multihdr_n:>5}  {multihdr_n/max(1,ok):7.2%}")

    if shape:
        print("\n【3】规模")
        print(f"  行 中位数 {st.median([r for r,_ in shape]):.0f}，最大 {max(r for r,_ in shape)}")
        print(f"  列 中位数 {st.median([c for _,c in shape]):.0f}，最大 {max(c for _,c in shape)}")

    print("\n【4】序列化成本（字符数均值，结构显式度的代价）")
    base = st.mean(cost["csv"]) if cost["csv"] else 1
    for k in ("csv", "markdown", "html"):
        print(f"  {k:<10}{st.mean(cost[k]):>9.0f}  {st.mean(cost[k])/base:5.2f}x")

    if conflicts:
        print("\n【5】与 WTQ 官方 TSV 的宽松比对（仅供参考，不作判定）")
        print("  说明：WTQ 的 TSV 经过有损归一化（删≤1非空列、合并表头、<br> 处理），")
        print("        差异不代表解析错误；下列数字用于发现「异常大」的偏差。")
        print(f"  单元格冲突率 中位数 {st.median(conflicts):.3%}，"
              f"均值 {st.mean(conflicts):.3%}，"
              f"冲突率>20% 的表 {sum(1 for c in conflicts if c > 0.2)}")

    if fails:
        print(f"\n【6】失败样例（前 {args.show_fail} 个，全部见 {args.out}）")
        for r in fails[: args.show_fail]:
            print(f"  - {r['file']}  {r['verdict']}  "
                  f"{r.get('reason', '')[:100]}")
    print(f"\n逐表明细：{args.out}")
    print("\n下一步：parse_error 的样例必须进 tests/ 做回归；"
          "用 L3 占比反推还差多少样本才能凑够每层 150 题。")


if __name__ == "__main__":
    main()
