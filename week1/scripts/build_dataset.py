#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按结构复杂度分层抽样，构建预实验评测集 v1。

依据 ``validate_parse.py`` 的实测结果（WTQ 2108 表）：
    L1 1499 表 / L2 66 表 / L3 543 表
L2 表数明显不足，脚本会告警并建议从 HiTab 补充。

产出
----
``data/processed/table_levels.json``  每张表的层级与结构统计（缓存，二次运行秒开）
``data/processed/bench_v1.jsonl``     抽样后的题目（含表路径、层级、gold）

用法
----
    python scripts/build_dataset.py --n-per-level 150 --seed 42
    python scripts/build_dataset.py --dry-run          # 只看可用量，不抽样
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tabagent.grid import parse_html_table         # noqa: E402

CANDIDATES = [
    "/root/autodl-tmp/data/WikiTableQuestions",
    str(_ROOT / "data" / "WikiTableQuestions"),
    str(Path.home() / "autodl-tmp/data/WikiTableQuestions"),
]
QTYPE_COLS = {"id", "utterance", "context", "targetValue"}


def short_key(path: str) -> str:
    """归一成 ``200-csv/1``（目录名 + 主干名，不含扩展名）。

    为什么必须去扩展名：WTQ 题目元数据里的 context 是 ``203-csv/591.csv``，
    而表文件是 ``203-csv/591.html`` —— 同一张表的不同扩展名。
    统一到"目录名/主干名"才能对齐。
    """
    parts = str(path).replace("\\", "/").strip().strip("/").split("/")
    parts = [p for p in parts if p]
    if not parts:
        return ""
    name = parts[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return f"{parts[-2]}/{stem}" if len(parts) >= 2 else stem


def find_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            sys.exit(f"数据目录不存在：{p}")
        return p
    for c in CANDIDATES:
        if Path(c).is_dir():
            return Path(c)
    sys.exit("找不到 WTQ 目录，用 --data-root 指定")


# ---------------------------------------------------------------- 表层级
CACHE_VERSION = 3          # 缓存结构/键规则变更时 +1，旧缓存自动失效


def build_level_cache(root: Path, cache: Path) -> dict[str, dict]:
    if cache.exists():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            data = None
        if (isinstance(data, dict) and data.get("__version") == CACHE_VERSION
                and isinstance(data.get("tables"), dict)):
            print(f"复用层级缓存：{cache}（{len(data['tables'])} 张表）")
            return data["tables"]
        print(f"缓存版本不符（或已损坏），重建：{cache}")

    cand = sorted(root.rglob("csv/*-csv/*.html"))
    # 官方表同时有 .html/.tsv/.csv/.table；优先取有配对 TSV 的，
    # 这样能自动排掉文档页等非表 HTML。若一个都没有（自造数据）则退回全量。
    with_tsv = [p for p in cand if p.with_suffix(".tsv").exists()]
    picked = with_tsv if with_tsv else cand
    # 去重：数据目录里若有多份克隆，short_key 会把它们合并成一张表
    uniq: dict[str, object] = {}
    for p in picked:
        uniq.setdefault(short_key(p.relative_to(root).as_posix()), p)
    tables = sorted(uniq.values())
    print(f"候选 HTML {len(cand)} 个，其中有配对 TSV {len(with_tsv)} 个，"
          f"去重后 {len(tables)} 张表")
    print(f"首次运行，解析 {len(tables)} 张表并写缓存…")
    out: dict[str, dict] = {}
    for p in tables:
        rel = short_key(p.relative_to(root).as_posix())
        try:
            g = parse_html_table(p.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:                      # noqa: BLE001
            print(f"  [跳过] {rel}: {type(e).__name__}: {e}")
            continue
        out[rel] = {
            "file": p.relative_to(root).as_posix(),
            "level": g.structure_level(),
            "rows": g.rows, "cols": g.cols,
            "header_depth": g.header_depth,
            "n_merged": len(g.merged),
        }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps({"__version": CACHE_VERSION, "tables": out},
                   ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"缓存已写入：{cache}")
    return out


# ---------------------------------------------------------------- 题目
def load_questions(root: Path) -> list[dict]:
    """读 data/*.tsv，按表名对齐。字段须含 id/utterance/context/targetValue。"""
    qs: list[dict] = []
    for path in sorted(glob.glob(str(root / "data" / "*.tsv"))):
        split = Path(path).stem
        # utf-8-sig：兼容带 BOM 的 TSV（Windows 工具常写 BOM）
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f, delimiter="\t")
            if not rd.fieldnames:
                continue
            rd.fieldnames = [n.strip().lstrip("\ufeff") for n in rd.fieldnames]
            if not QTYPE_COLS <= set(rd.fieldnames):
                continue
            for row in rd:
                ctx = short_key((row.get("context") or "").strip())
                utt = (row.get("utterance") or "").strip()
                gold = (row.get("targetValue") or "").strip()
                if not ctx or not utt:
                    continue
                qs.append({"qid": row.get("id", ""), "split": split,
                           "table": ctx, "question": utt, "gold": gold})
    return qs


# ---------------------------------------------------------------- 抽样
def stratified_sample(questions: list[dict], levels: dict[str, dict],
                      n_per_level: int, seed: int, max_per_table: int) -> list[dict]:
    """按层抽样：层内轮转取题，使涉及的表格尽量分散。

    轮转（第 1 轮每表取 1 题，第 2 轮再取 1 题…）比"随机抽题"更不容易
    被少数大表主导——WTQ 单表最多挂十几道题。
    """
    rng = random.Random(seed)
    by_level: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        meta = levels.get(q["table"])
        if not meta:
            continue
        q.update(meta)
        by_level[meta["level"]].append(q)

    picked: list[dict] = []
    for lv in ("L1", "L2", "L3"):
        pool = by_level.get(lv, [])
        rng.shuffle(pool)
        by_table: dict[str, list[dict]] = defaultdict(list)
        for q in pool:
            by_table[q["table"]].append(q)
        tables = sorted(by_table)
        rng.shuffle(tables)

        got: list[dict] = []
        for _round in range(max_per_table):
            for t in tables:
                if len(by_table[t]) > _round:
                    got.append(by_table[t][_round])
                    if len(got) >= n_per_level:
                        break
            if len(got) >= n_per_level:
                break
        got = got[:n_per_level]
        for i, q in enumerate(got):
            q["item_id"] = f"{lv}-{i:04d}"
        picked.extend(got)
        print(f"  {lv}: 可用题 {len(pool):>6}（{len(tables)} 表） → 抽 {len(got)} 题"
              f"（覆盖 {len({q['table'] for q in got})} 表）")
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--n-per-level", type=int, default=150)
    ap.add_argument("--max-per-table", type=int, default=3,
                    help="同一张表最多取几题（限制单表主导）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="只统计可用量")
    ap.add_argument("--levels-cache", default="data/processed/table_levels.json")
    ap.add_argument("--out", default="data/processed/bench_v1.jsonl")
    args = ap.parse_args()

    root = find_root(args.data_root)
    print("=" * 66)
    print(f"数据目录：{root}")
    levels = build_level_cache(root, _ROOT / args.levels_cache)

    cnt = defaultdict(int)
    for m in levels.values():
        cnt[m["level"]] += 1
    print("\n表数分布：" + "，".join(f"{k}={cnt[k]}" for k in ("L1", "L2", "L3")))

    questions = load_questions(root)
    # 去重：WTQ 的 data/ 里有多个划分文件会重复收录同一题
    seen, uniq = set(), []
    for q in questions:
        k = (q["qid"], q["table"], q["question"])   # 不含 split
        if k not in seen:
            seen.add(k)
            uniq.append(q)
    if len(uniq) != len(questions):
        print(f"题目去重：{len(questions)} → {len(uniq)}")
    questions = uniq
    print(f"题目总数：{len(questions)}（来自 data/*.tsv）")
    if not questions:
        sys.exit("没有读到题目。检查 data/ 下是否有 *.tsv 且含 id/utterance/context/targetValue")

    # join 自诊断：命不中时打印两边的样例，避免"静默 0 题"
    matched = sum(1 for q in questions if q["table"] in levels)
    if questions and matched == 0:
        print("\n⚠ 题目与表 0 命中，样例对比：")
        print("   context 样例 :", [q["table"] for q in questions[:3]])
        print("   cache 键样例 :", list(levels)[:3])
    elif questions:
        print(f"题目-表 命中率：{matched / len(questions):.1%}")

    # 每层可选题量
    avail: dict[str, set] = defaultdict(set)
    table_cnt: dict[str, int] = defaultdict(int)
    for q in questions:
        m = levels.get(q["table"])
        if m:
            avail[m["level"]].add(q["qid"])
            table_cnt[m["level"]] += 1

    print("\n按层可用量：")
    need_tables = {}
    for lv in ("L1", "L2", "L3"):
        nq, nt = len(avail[lv]), cnt[lv]
        print(f"  {lv}: {nq:>6} 题 / {nt:>5} 表"
              f"   （每题量需求 {args.n_per_level} → {'够' if nq >= args.n_per_level else '不够'}）")
        need_tables[lv] = nt

    print("\n可用量表（按每表最多取 %d 题估算）：" % args.max_per_table)
    for lv in ("L1", "L2", "L3"):
        cap = min(args.n_per_level, need_tables[lv] * args.max_per_table)
        ok = "✓" if cap >= args.n_per_level else "✗ 不足"
        print(f"  {lv}: 至多 {cap:>4} 题 {ok}")

    if min(need_tables.values()) * args.max_per_table < args.n_per_level:
        print("\n⚠ L2 表数不足，建议从 HiTab 补多级表头样本（其 98.1% 为层级表）")

    if args.dry_run:
        return

    picked = stratified_sample(questions, levels, args.n_per_level,
                               args.seed, args.max_per_table)
    out = _ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for q in picked:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"\n已写出 {len(picked)} 题 → {out}")
    print("下一步：人工抽检 30 条，确认问题与表对得上，再跑推理。")


if __name__ == "__main__":
    main()
