#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预实验结果分析：出图 + 配对效应 + 成本曲线。

输入 ``results/r1/predictions.jsonl``（run_experiment.py 产出），输出：

* ``fig_level_heatmap.png``  格式 × 结构层级 准确率热力图
* ``fig_cost_acc.png``       准确率 vs prompt token（成本-收益曲线）
* ``fig_paired_forest.png``  各格式相对 HTML 的配对差值（95% bootstrap CI）
* ``summary.md``             可直接贴进周报/论文的数字汇总

图内标签用英文，避免 AutoDL 上缺中文字体导致豆腐块。

用法
----
    python scripts/analyze.py --pred results/r1/predictions.jsonl --out results/r1
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]

COLORS = {"csv": "#7F8C8D", "markdown": "#2E86C1",
          "html": "#C0392B", "html+card": "#B7950B"}
LEVELS = ["L1", "L2", "L3"]


# ---------------------------------------------------------------- 数据
def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"预测文件为空：{path}")
    return rows


def boot_ci(flags: list[bool], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = len(flags)
    accs = []
    for _ in range(n):
        s = sum(flags[rng.randrange(m)] for _ in range(m))
        accs.append(s / m)
    accs.sort()
    return accs[int(0.025 * n)], accs[int(0.975 * n)]


def boot_diff(a: dict[str, bool], b: dict[str, bool],
              n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """配对差值 a-b 的 bootstrap 置信区间（同一批题目重采样）。"""
    keys = sorted(set(a) & set(b))
    rng = random.Random(seed)
    m = len(keys)
    obs = (sum(a[k] for k in keys) - sum(b[k] for k in keys)) / m
    ds = []
    for _ in range(n):
        idx = [keys[rng.randrange(m)] for _ in range(m)]
        ds.append((sum(a[k] for k in idx) - sum(b[k] for k in idx)) / m)
    ds.sort()
    return obs, ds[int(0.025 * n)], ds[int(0.975 * n)]


# ---------------------------------------------------------------- 图
def fig_heatmap(acc: dict, formats: list[str], out: Path) -> None:
    mat = np.array([[acc.get((f, lv), np.nan) for lv in LEVELS] for f in formats])
    fig, ax = plt.subplots(figsize=(5.6, 0.85 * len(formats) + 1.9))
    v = mat[~np.isnan(mat)] * 100
    lo = (v.min() - 0.8) if v.size else 0
    hi = (v.max() + 0.8) if v.size else 1
    if hi - lo < 4:                      # 太窄时给个最小色阶跨度，避免全同色
        mid = (lo + hi) / 2; lo, hi = mid - 2, mid + 2
    im = ax.imshow(mat * 100, cmap="RdYlGn", vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels(["L1 flat", "L2 multi-header", "L3 merged"], fontsize=9)
    ax.set_yticks(range(len(formats)))
    ax.set_yticklabels(formats, fontsize=9)
    for i in range(len(formats)):
        for j in range(len(LEVELS)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.1f}", ha="center", va="center",
                        fontsize=10, fontweight="bold", color="#1B1B1B")
    ax.set_title("Accuracy by format x structure level (%)",
                 fontsize=10.5, fontweight="bold", pad=8)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    fig.tight_layout()
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


def fig_cost_acc(acc: dict, tok: dict, ci: dict, formats: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for f in formats:
        x, y = tok.get(f, 0), acc.get(f, 0) * 100
        lo, hi = ci.get(f, (y, y))
        ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="o",
                    ms=9, capsize=4, lw=1.1,
                    color=COLORS.get(f, "#333"), label=f)
        ax.annotate(f, (x, y), textcoords="offset points", xytext=(9, -4),
                    fontsize=8.5, color=COLORS.get(f, "#333"))
    xs = [tok.get(f, 0) for f in formats]
    ax.set_xlabel("Mean prompt tokens (cost)", fontsize=9.5)
    ax.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax.set_title("Cost vs accuracy: more structure, slightly better, much costlier",
                 fontsize=10, fontweight="bold", pad=8)
    ax.grid(ls=":", lw=0.6, color="#CCC")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if xs and max(xs) > 0:
        ax.set_xlim(min(xs) * 0.92, max(xs) * 1.08)
    if not any(f == "html" for f in formats):
        pass
    fig.tight_layout()
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


def fig_forest(diffs: list[tuple[str, float, float, float]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 0.6 * len(diffs) + 1.8))
    ys = np.arange(len(diffs))
    for y, (name, obs, lo, hi) in zip(ys, diffs):
        ax.plot([lo * 100, hi * 100], [y, y], lw=2.0, color="#2471A3",
                solid_capstyle="round")
        ax.plot(obs * 100, y, "o", ms=8, color="#C0392B")
        ax.text(hi * 100 + 0.15, y, f"{obs*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]",
                va="center", fontsize=8.2)
    ax.axvline(0, ls="--", lw=1.0, color="#666")
    ax.set_yticks(ys)
    ax.set_yticklabels([d[0] for d in diffs], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy difference vs HTML (pp), 95% bootstrap CI", fontsize=9)
    ax.set_title("Paired comparison (same 450 questions)",
                 fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", ls=":", lw=0.6, color="#CCC")
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    low = min(min(d[2] for d in diffs) * 100, -1) - 1.0
    ax.set_xlim(low, max(max(d[3] for d in diffs) * 100, 1) + 5.5)
    fig.tight_layout()
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/r1/predictions.jsonl")
    ap.add_argument("--out", default="results/r1")
    ap.add_argument("--ref", default="html", help="配对比较的参照格式")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    rows = load(_ROOT / args.pred)
    out_dir = _ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    formats = sorted({r["fmt"] for r in rows},
                     key=lambda f: ["csv", "markdown", "html", "html+card"].index(f)
                     if f in ["csv", "markdown", "html", "html+card"] else 99)

    acc: dict[tuple[str, str], float] = {}
    acc_fmt: dict[str, float] = {}
    ci: dict[str, tuple[float, float]] = {}
    tok: dict[str, float] = {}
    flags: dict[str, dict[str, bool]] = defaultdict(dict)

    for f in formats:
        sub = [r for r in rows if r["fmt"] == f]
        fs = [bool(r["ok"]) for r in sub]
        acc_fmt[f] = sum(fs) / len(fs)
        ci[f] = boot_ci(fs, args.boot)
        tok[f] = sum(r["prompt_tokens"] for r in sub) / len(sub)
        for r in sub:
            flags[f][r["item_id"]] = bool(r["ok"])
        for lv in LEVELS:
            s2 = [r for r in sub if r["level"] == lv]
            if s2:
                acc[(f, lv)] = sum(bool(r["ok"]) for r in s2) / len(s2)

    # ---------- 图 ----------
    fig_heatmap(acc, formats, out_dir / "fig_level_heatmap.png")
    fig_cost_acc(acc_fmt, tok, ci, formats, out_dir / "fig_cost_acc.png")

    diffs = []
    if args.ref in flags:
        for f in formats:
            if f == args.ref:
                continue
            obs, lo, hi = boot_diff(flags[f], flags[args.ref], args.boot)
            diffs.append((f"{f} vs {args.ref}", obs, lo, hi))
        if diffs:
            fig_forest(diffs, out_dir / "fig_paired_forest.png")

    # ---------- 文本汇总 ----------
    lines = ["# 预实验结果汇总", "",
             f"样本：{len(flags[formats[0]])} 题 × {len(formats)} 格式", "",
             "## 1 总表", "",
             "| 格式 | 准确率 | 95% CI | prompt token | 相对成本 |",
             "|---|---|---|---|---|"]
    base = tok[formats[0]]
    for f in formats:
        lo, hi = ci[f]
        lines.append(f"| {f} | {acc_fmt[f]:.2%} | "
                     f"[{lo:.2%}, {hi:.2%}] | {tok[f]:.0f} | {tok[f]/base:.2f}x |")

    lines += ["", "## 2 格式 × 层级", "",
              "| 格式 | " + " | ".join(LEVELS) + " |",
              "|---|" + "---|" * len(LEVELS)]
    for f in formats:
        cells = [f"{acc[(f, lv)]:.1%}" if (f, lv) in acc else "—" for lv in LEVELS]
        lines.append(f"| {f} | " + " | ".join(cells) + " |")

    lines += ["", "## 3 配对差值（vs " + args.ref + "）", ""]
    for name, obs, lo, hi in diffs:
        sig = "**显著**" if (lo > 0 or hi < 0) else "不显著（CI 含 0）"
        lines.append(f"- {name}: {obs*100:+.2f} pp，95% CI "
                     f"[{lo*100:+.2f}, {hi*100:+.2f}]，{sig}")

    # H1 检验：L3 上的差距是否大于 L1
    if all((f, "L1") in acc and (f, "L3") in acc for f in formats):
        lines += ["", "## 4 H1 检验：差距是否随复杂度放大", ""]
        for i, f1 in enumerate(formats):
            for f2 in formats[i + 1:]:
                g1 = (acc[(f1, "L1")] - acc[(f2, "L1")]) * 100
                g3 = (acc[(f1, "L3")] - acc[(f2, "L3")]) * 100
                lines.append(f"- {f1} − {f2}: L1 {g1:+.1f} pp → L3 {g3:+.1f} pp")

    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\n图与汇总已写入：{out_dir}")


if __name__ == "__main__":
    main()
