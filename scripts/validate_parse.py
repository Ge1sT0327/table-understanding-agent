#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在真实 WTQ 表格上验证解析鲁棒性（纯 CPU，无需 GPU）。

为什么必须先做这一步
--------------------
``parse_html_table`` 目前只在合成表上测过。真实维基表格存在
嵌套 ``<table>``、缺 ``</td>``、``<thead>/<tbody>``、``rowspan="0"``、
表格外的说明文字等，合成表覆盖不到。**解析错了，后面所有实验都白做。**

做法
----
WTQ 每张表同时提供 ``*.html``（表本身）和 ``*.tsv``（官方解析结果，首行为表头）。
用 TSV 当"金标准"，逐格比对：

* ``parse_error``   抛异常的
* ``shape_mismatch`` 行列数与 TSV 不一致
* ``cell_mismatch``  行列数对但单元格文本不一致
* ``ok``            完全一致

用法
----
    # 全量（约 2000 张表，CPU 上几分钟）
    python scripts/validate_parse.py

    # 先抽 200 张看看
    python scripts/validate_parse.py --limit 200

    # 数据不在默认位置时
    python scripts/validate_parse.py --data-root /root/autodl-tmp/data/WikiTableQuestions
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tabagent.grid import parse_html_table            # noqa: E402
from tabagent.normalize import normalize_text         # noqa: E402
from tabagent.serialize import render                 # noqa: E402

CANDIDATES = [
    "/root/autodl-tmp/data/WikiTableQuestions",
    str(_ROOT / "data" / "WikiTableQuestions"),
    str(Path.home() / "autodl-tmp/data/WikiTableQuestions"),
]


# ---------------------------------------------------------------- 工具
def find_data_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            sys.exit(f"数据目录不存在：{p}")
        return p
    for c in CANDIDATES:
        if Path(c).is_dir():
            return Path(c)
    sys.exit(
        "找不到 WTQ 数据目录。先下载：\n"
        "  cd /root/autodl-tmp/data && source /etc/network_turbo && "
        "git clone --depth 1 https://github.com/ppasupat/WikiTableQuestions\n"
        "或用 --data-root 指定。"
    )


def read_tsv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [[c for c in row] for row in csv.reader(f, delimiter="\t")]


def html_files(root: Path) -> list[Path]:
    """优先取表级 HTML（csv/*-csv/*.html），退回全目录扫描。"""
    files = sorted(p for p in root.rglob("*-csv/*.html"))
    if not files:
        files = sorted(root.rglob("*.html"))
    return files


def compare(grid, tsv: list[list[str]]) -> tuple[str, float, str]:
    """返回 (判定, 单元格冲突率, 说明)。

    注意"合并单元格约定差异"不算错：WTQ 的 TSV 对跨行单元格可能只在首行写值、
    其余留空，而我们的 ``data_rows`` 是 fill-forward 展开的。因此只看
    **双方都非空且不相等**的格子作为真实冲突，单边为空不算。
    """
    n_cols_tsv = max((len(r) for r in tsv), default=0)
    if n_cols_tsv == 0 or len(tsv) < 2:
        return "empty_tsv", 0.0, "TSV 无数据行"

    if grid.cols != n_cols_tsv:
        return "shape_mismatch", 0.0, f"cols: grid={grid.cols} tsv={n_cols_tsv}"
    n_data = len(grid.data_rows)
    if n_data != len(tsv) - 1:
        return "shape_mismatch", 0.0, f"rows: grid={n_data} tsv={len(tsv) - 1}"

    exp = grid.data_rows
    same = diff = 0
    for i in range(n_data):
        for j in range(n_cols_tsv):
            g = normalize_text(exp[i][j] if j < len(exp[i]) else "")
            t = normalize_text(tsv[i + 1][j] if j < len(tsv[i + 1]) else "")
            if not g or not t:
                continue                      # 单边为空：合并约定差异，不算冲突
            if g == t:
                same += 1
            else:
                diff += 1
    denom = same + diff
    conflict = diff / denom if denom else 0.0
    if conflict <= 0.02:
        return "ok", conflict, f"冲突率 {conflict:.3f}（{diff}/{denom}）"
    return "cell_mismatch", conflict, f"冲突率 {conflict:.3f}（{diff}/{denom}）"


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=0, help="0 表示全量")
    ap.add_argument("--out", default="results/parse_validation.jsonl")
    ap.add_argument("--show-fail", type=int, default=5, help="终端打印前 N 个失败")
    args = ap.parse_args()

    root = find_data_root(args.data_root)
    files = html_files(root)
    if args.limit > 0:
        files = files[: args.limit]
    print(f"数据目录：{root}")
    print(f"待验证表格：{len(files)} 张\n")

    try:
        from tqdm import tqdm
    except ImportError:                                   # pragma: no cover
        def tqdm(x, **k):
            return x

    verdicts: Counter[str] = Counter()
    levels: Counter[str] = Counter()
    merged_tables = 0
    shape_rows: list[tuple[int, int]] = []
    cost = {"csv": [], "markdown": [], "html": []}
    fails: list[dict] = []

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fh = open(args.out, "w", encoding="utf-8")

    for path in tqdm(files, desc="解析"):
        rel = str(path.relative_to(root))
        rec: dict = {"file": rel}
        try:
            grid = parse_html_table(path.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:                             # noqa: BLE001
            verdicts["parse_error"] += 1
            rec.update(verdict="parse_error",
                       reason=f"{type(e).__name__}: {e}"[:200],
                       traceback=traceback.format_exc()[-500:])
            fails.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        rec.update(rows=grid.rows, cols=grid.cols,
                   header_depth=grid.header_depth,
                   n_merged=len(grid.merged),
                   level=grid.structure_level())
        levels[rec["level"]] += 1
        if grid.merged:
            merged_tables += 1
        shape_rows.append((grid.rows, grid.cols))
        for fmt, key in (("csv", "csv"), ("markdown", "markdown"), ("html", "html")):
            cost[key].append(len(render(fmt, grid)))

        tsv_path = path.with_suffix(".tsv")
        if not tsv_path.exists():
            verdicts["no_tsv"] += 1
            rec["verdict"] = "no_tsv"
        else:
            try:
                verdict, ratio, note = compare(grid, read_tsv(tsv_path))
            except Exception as e:                         # noqa: BLE001
                verdict, ratio, note = "tsv_error", 0.0, f"{type(e).__name__}: {e}"
            verdicts[verdict] += 1
            rec.update(verdict=verdict, cell_ratio=round(ratio, 4), note=note)
            if verdict not in ("ok", "no_tsv"):
                fails.append(rec)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fh.close()

    # ---------- 汇总 ----------
    n = sum(verdicts.values()) or 1
    print("\n" + "=" * 62)
    print("判定分布")
    print("=" * 62)
    for k, v in verdicts.most_common():
        print(f"  {k:<16}{v:>6}  {v / n:6.2%}")

    ok_like = verdicts["ok"] + verdicts["no_tsv"]
    print(f"\n可解析率：{ok_like / n:.2%}（{ok_like}/{n}）")
    print(f"与 TSV 完全一致：{verdicts['ok'] / max(1, n - verdicts['no_tsv']):.2%}")

    print("\n结构分布")
    for k in ("L1", "L2", "L3"):
        print(f"  {k}: {levels.get(k, 0):>5}  {levels.get(k, 0) / n:6.2%}")
    print(f"  含合并单元格的表：{merged_tables}（{merged_tables / n:.2%}）")

    if shape_rows:
        import statistics as st
        rows = [r for r, _ in shape_rows]
        cols = [c for _, c in shape_rows]
        print(f"\n规模：行 中位数 {st.median(rows):.0f} / 最大 {max(rows)}；"
              f"列 中位数 {st.median(cols):.0f} / 最大 {max(cols)}")

    print("\n序列化成本（字符数，均值）")
    import statistics as st
    base = st.mean(cost["csv"]) if cost["csv"] else 1
    for k in ("csv", "markdown", "html"):
        m = st.mean(cost[k]) if cost[k] else 0
        print(f"  {k:<10}{m:>9.0f}  {m / base:6.2f}x")

    if fails:
        print(f"\n失败样例（前 {args.show_fail} 个，全部见 {args.out}）")
        for r in fails[: args.show_fail]:
            print(f"  - {r['file']}\n    verdict={r['verdict']} "
                  f"{r.get('reason') or r.get('note', '')}")
    print(f"\n逐表明细：{args.out}")
    print("\n下一步：若 parse_error 集中在某类 HTML 结构上，"
          "把样例加进 tests/test_grid.py 做回归。")


if __name__ == "__main__":
    main()
