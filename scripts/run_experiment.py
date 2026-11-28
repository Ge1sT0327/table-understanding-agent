#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预实验主执行器：格式 × 结构层级 的配对评测。

流程
----
bench_v1.jsonl → 每张表解析成 Grid → 渲染 N 种格式 → 长度过滤
→ 批量推理 → 判分 → 汇总 + McNemar 配对检验

两个关键设计
------------
1. **配对不可破坏**：长度过滤在"题"级进行——只要任一格式超长，
   整题从所有格式中剔除。否则会出现"A 格式有 450 题、B 格式只有
   380 题"的不可比情况。
2. **超限本身是数据**：大表用 HTML 装不进上下文，这正是"结构显式度
   的 token 成本"维度的实证。超限统计写入 metrics.json，不静默丢弃。

用法
----
    # 无 GPU 自检
    python scripts/run_experiment.py --fake --limit 12

    # 真实推理（vLLM 离线）
    python scripts/run_experiment.py --formats csv,markdown,html,html+card \\
        --max-model-len 32768 --out results/r1

    # 兜底后端
    python scripts/run_experiment.py --hf   ...
    python scripts/run_experiment.py --serve ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# AutoDL 上 OMP_NUM_THREADS 常被设成非法值，libgomp 会刷一堆警告
_omp = os.environ.get("OMP_NUM_THREADS", "")
if _omp and not _omp.isdigit():
    os.environ["OMP_NUM_THREADS"] = "8"

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tabagent.grid import parse_html_table          # noqa: E402
from tabagent.normalize import check                # noqa: E402
from tabagent.serialize import FORMATS, render      # noqa: E402

CANDIDATES = [
    "/root/autodl-tmp/data/WikiTableQuestions",
    str(_ROOT / "data" / "WikiTableQuestions"),
]
PROMPT = """你是一名表格分析助手。下面是一张表格：

{table}

请根据表格回答问题。只输出最终答案，不要解释。

问题：{question}
答案："""


# ---------------------------------------------------------------- 数据
def find_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for c in CANDIDATES:
        if Path(c).is_dir():
            return Path(c)
    sys.exit("找不到 WTQ 目录，用 --data-root 指定")


def load_bench(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if not items:
        sys.exit(f"评测集为空：{path}")
    return items


def stratified_limit(bench: list[dict], limit: int) -> list[dict]:
    """跨层轮转取，避免 --limit 只命中 bench 头部（全 L1）。"""
    by_level: dict[str, list[dict]] = defaultdict(list)
    for it in bench:
        by_level[it["level"]].append(it)
    order: list[dict] = []
    cursor = {k: 0 for k in by_level}
    while len(order) < limit:
        progressed = False
        for lv in sorted(by_level):
            if cursor[lv] < len(by_level[lv]):
                order.append(by_level[lv][cursor[lv]])
                cursor[lv] += 1
                progressed = True
                if len(order) >= limit:
                    break
        if not progressed:
            break
    return order


def build_jobs(bench: list[dict], root: Path, formats: list[str]) -> tuple[list[dict], list]:
    """每个 (题目, 格式) 一条 job；同表只解析一次。"""
    grid_cache: dict[str, object] = {}
    jobs: list[dict] = []
    skipped: list[tuple[str, str, str]] = []
    for it in bench:
        rel = it.get("file")
        if not rel:                       # 兼容旧版 bench（无 file 字段）
            cand = [f"csv/{it['table']}.html", f"{it['table']}.html"]
            rel = next((c for c in cand if (root / c).exists()), cand[0])
        if rel not in grid_cache:
            try:
                grid_cache[rel] = parse_html_table(
                    (root / rel).read_text(encoding="utf-8", errors="replace"))
            except Exception as e:        # noqa: BLE001
                grid_cache[rel] = e
        g = grid_cache[rel]
        if isinstance(g, Exception):
            skipped.append((it["item_id"], rel, f"{type(g).__name__}: {g}"))
            continue
        for fmt in formats:
            table_text = render(fmt, g)
            jobs.append({
                "item_id": it["item_id"], "fmt": fmt, "level": it["level"],
                "question": it["question"], "gold": it["gold"],
                "table_chars": len(table_text),
                "prompt": PROMPT.format(table=table_text, question=it["question"]),
            })
    if skipped:
        print(f"\n⚠ 表解析失败 {len(skipped)} 条（涉及 {len({s[1] for s in skipped})} 张表）")
        for iid, rel, err in skipped[:5]:
            print(f"   {iid}  {rel}\n     {err[:180]}")
        if len(skipped) > 5:
            print(f"   … 其余 {len(skipped) - 5} 条")
    return jobs, skipped


# ---------------------------------------------------------------- 长度过滤
def count_tokens(jobs: list[dict], model: str, fake: bool) -> None:
    """给每条 job 算精确 prompt token 数（用模型自带 tokenizer）。"""
    tok = None
    if not fake:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model)
        except Exception as e:            # noqa: BLE001
            print(f"  [提示] 无法加载 tokenizer（{type(e).__name__}），用字符数估算")
    for j in jobs:
        if tok is not None:
            text = tok.apply_chat_template(
                [{"role": "user", "content": j["prompt"]}],
                add_generation_prompt=True, tokenize=False)
            j["prompt_tokens"] = len(tok(text, add_special_tokens=False).input_ids)
        else:
            j["prompt_tokens"] = len(j["prompt"]) // 2      # 中文粗估


def filter_paired(jobs: list[dict], budget: int) -> tuple[list[dict], dict]:
    """题级长度过滤：任一格式超限 → 整题剔除，保住配对。"""
    per_item: dict[str, list[dict]] = defaultdict(list)
    for j in jobs:
        per_item[j["item_id"]].append(j)

    kept: list[dict] = []
    dropped: list[dict] = []
    for iid, js in per_item.items():
        mx = max(j["prompt_tokens"] for j in js)
        if mx <= budget:
            kept.extend(js)
        else:
            worst = max(js, key=lambda x: x["prompt_tokens"])
            dropped.append({"item_id": iid, "level": js[0]["level"],
                            "max_tokens": mx, "worst_fmt": worst["fmt"]})
    kept.sort(key=lambda j: (j["item_id"], j["fmt"]))

    stats = {"budget": budget, "n_items_total": len(per_item),
             "n_items_kept": len(per_item) - len(dropped),
             "n_jobs_kept": len(kept), "n_dropped": len(dropped),
             "dropped_by_level": dict(Counter(d["level"] for d in dropped)),
             "dropped_by_worst_fmt": dict(Counter(d["worst_fmt"] for d in dropped))}
    return kept, {"stats": stats, "dropped": dropped}


def report_length_filter(res: dict) -> None:
    s = res["stats"]
    print(f"\n长度过滤（上限 {s['budget']} token）")
    print(f"  题目 {s['n_items_total']} → 保留 {s['n_items_kept']}"
          f"（剔除 {s['n_dropped']}，{s['n_dropped'] / max(1, s['n_items_total']):.1%}）")
    if s["n_dropped"]:
        print(f"  按层剔除：{s['dropped_by_level']}")
        print(f"  因哪个格式超限：{s['dropped_by_worst_fmt']}")
        print("  说明：大表装不进上下文本身就是『结构显式度的 token 成本』的证据，")


# ---------------------------------------------------------------- 推理后端
def run_fake(jobs: list[dict], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    acc = {"csv": 0.45, "markdown": 0.50, "html": 0.70, "html+card": 0.72}
    for j in jobs:
        p = acc.get(j["fmt"], 0.5)
        j["answer"] = j["gold"] if rng.random() < p else "WRONG"
        j["output_tokens"] = 4
    return jobs


def run_vllm(jobs: list[dict], args) -> list[dict]:
    from vllm import LLM, SamplingParams

    print(f"\n加载模型：{args.model}（max_model_len={args.max_model_len}）")
    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16",
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem_util,
              enforce_eager=True, trust_remote_code=True)
    print(f"加载耗时 {time.time() - t0:.1f}s")

    msgs = [[{"role": "user", "content": j["prompt"]}] for j in jobs]
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    t1 = time.time()
    outs = llm.chat(msgs, sampling_params=sp, use_tqdm=True)
    dt = time.time() - t1
    print(f"推理 {len(jobs)} 次，耗时 {dt:.1f}s"
          f"（{dt / max(1, len(jobs)):.3f}s/条，吞吐 {len(jobs) / dt:.1f} 条/s）")
    for j, o in zip(jobs, outs):
        j["answer"] = o.outputs[0].text.strip()
        j["output_tokens"] = len(o.outputs[0].token_ids)
    return jobs


def run_hf(jobs: list[dict], args) -> list[dict]:
    """transformers 直推（兜底后端）。比 vLLM 慢一个数量级，但依赖最小。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n加载模型（transformers 后端）：{args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    t0 = time.time()
    for i, j in enumerate(jobs, 1):
        text = tok.apply_chat_template([{"role": "user", "content": j["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        gen = out[0][enc.input_ids.shape[1]:]
        j["answer"] = tok.decode(gen, skip_special_tokens=True).strip()
        j["output_tokens"] = int(gen.shape[0])
        if i % 50 == 0:
            print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s")
    print(f"完成 {len(jobs)} 次，耗时 {time.time() - t0:.1f}s")
    return jobs


def run_serve(jobs: list[dict], args) -> list[dict]:
    from openai import OpenAI

    c = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=180)
    t0 = time.time()
    for j in jobs:
        r = c.chat.completions.create(
            model=args.served_model_name,
            messages=[{"role": "user", "content": j["prompt"]}],
            temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
        j["answer"] = (r.choices[0].message.content or "").strip()
        j["prompt_tokens"] = r.usage.prompt_tokens if r.usage else j.get("prompt_tokens", -1)
        j["output_tokens"] = r.usage.completion_tokens if r.usage else -1
    print(f"服务模式完成 {len(jobs)} 次，耗时 {time.time() - t0:.1f}s")
    return jobs


# ---------------------------------------------------------------- 判分与统计
def score(jobs: list[dict]) -> list[dict]:
    for j in jobs:
        r = check(j.get("answer", ""), j["gold"])
        j["ok"] = r.ok
        j["status"] = r.status
    return jobs


def paired_mcnemar(a: dict[str, bool], b: dict[str, bool]) -> dict:
    keys = set(a) & set(b)
    n01 = sum(1 for k in keys if a[k] and not b[k])
    n10 = sum(1 for k in keys if b[k] and not a[k])
    m = n01 + n10
    if m == 0:
        return {"n01": n01, "n10": n10, "p": 1.0}
    from scipy.stats import chi2
    stat = (abs(n01 - n10) - 1) ** 2 / m
    return {"n01": n01, "n10": n10, "stat": round(stat, 3),
            "p": float(f"{1 - chi2.cdf(stat, 1):.4g}")}


def summarize(jobs: list[dict], formats: list[str], levels: list[str]) -> dict:
    out: dict = {"by_format": {}, "by_format_level": {}, "paired": {}}
    for fmt in formats:
        sub = [j for j in jobs if j["fmt"] == fmt]
        if not sub:
            continue
        n = len(sub)
        out["by_format"][fmt] = {
            "n": n,
            "acc": round(sum(j["ok"] for j in sub) / n, 4),
            "parse_fail": round(sum(j["status"] == "empty" for j in sub) / n, 4),
            "prompt_tokens": round(sum(j["prompt_tokens"] for j in sub) / n),
            "table_chars": round(sum(j["table_chars"] for j in sub) / n),
        }
        for lv in levels:
            s2 = [j for j in sub if j["level"] == lv]
            if s2:
                out["by_format_level"][f"{fmt}|{lv}"] = {
                    "n": len(s2),
                    "acc": round(sum(j["ok"] for j in s2) / len(s2), 4),
                }
    if "html" in formats:
        base = {j["item_id"]: j["ok"] for j in jobs if j["fmt"] == "html"}
        for fmt in formats:
            if fmt == "html":
                continue
            cur = {j["item_id"]: j["ok"] for j in jobs if j["fmt"] == fmt}
            out["paired"][f"html_vs_{fmt}"] = paired_mcnemar(base, cur)
    return out


def print_report(s: dict, formats: list[str], levels: list[str]) -> None:
    print("\n" + "=" * 74)
    print("按格式")
    print("-" * 74)
    print(f"{'格式':<12}{'n':>5}{'准确率':>9}{'解析失败':>10}{'prompt tok':>13}{'表字符':>9}")
    for fmt in formats:
        d = s["by_format"].get(fmt)
        if d:
            print(f"{fmt:<12}{d['n']:>5}{d['acc']:>9.2%}{d['parse_fail']:>10.2%}"
                  f"{d['prompt_tokens']:>13}{d['table_chars']:>9}")

    print("\n按 格式 × 结构层级")
    print("-" * 74)
    print(f"{'格式':<12}" + "".join(f"{lv:>13}" for lv in levels))
    for fmt in formats:
        row = f"{fmt:<12}"
        for lv in levels:
            d = s["by_format_level"].get(f"{fmt}|{lv}")
            cell = f"{d['acc']:.1%}" if d else "—"
            row += f"{cell:>13}"
        print(row)

    if s["paired"]:
        print("\n配对检验（McNemar，vs html）")
        print("-" * 74)
        for k, v in s["paired"].items():
            print(f"  {k:<22} n01={v['n01']:<4} n10={v['n10']:<4} p={v.get('p')}")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/processed/bench_v1.jsonl")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--formats", default="csv,markdown,html")
    ap.add_argument("--levels", default="L1,L2,L3")
    ap.add_argument("--out", default="results/r1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--fake", action="store_true", help="假模型，无 GPU 自测")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--hf", action="store_true", help="transformers 直推（兜底，慢）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model-name", default="qwen7b")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-prompt-tokens", type=int, default=0,
                    help="0 表示自动 = max_model_len - max_tokens - 32")
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        sys.exit(f"未知格式 {bad}，可选 {sorted(FORMATS)}")

    try:
        from lxml import etree  # noqa: F401
    except Exception as e:                                  # noqa: BLE001
        sys.exit(f"环境缺少可用的 lxml.etree：{type(e).__name__}: {e}\n"
                 f"  解释器：{sys.executable}\n"
                 f"  修复：pip install --force-reinstall --no-cache-dir lxml")

    root = find_root(args.data_root)
    bench = load_bench(_ROOT / args.bench)
    if args.limit:
        bench = stratified_limit(bench, args.limit)
    print(f"评测集：{len(bench)} 题；格式：{formats}")

    jobs, skipped = build_jobs(bench, root, formats)
    print(f"渲染完成：{len(jobs)} 条（题目 × 格式）")
    if not jobs:
        sys.exit("没有可推理的 job（见上方跳过原因）")
    if args.strict and skipped:
        sys.exit("--strict：存在解析失败的表，已退出")

    budget = args.max_prompt_tokens or (args.max_model_len - args.max_tokens - 32)
    count_tokens(jobs, args.model, args.fake)
    jobs, filt = filter_paired(jobs, budget)
    report_length_filter(filt)
    if not jobs:
        sys.exit("长度过滤后没有剩余 job，请提高 --max-model-len")

    out_dir = _ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.fake:
        jobs = run_fake(jobs)
    elif args.serve:
        jobs = run_serve(jobs, args)
    elif args.hf:
        jobs = run_hf(jobs, args)
    else:
        jobs = run_vllm(jobs, args)
    jobs = score(jobs)

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for j in jobs:
            j.pop("prompt", None)
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    if filt["dropped"]:
        (out_dir / "dropped_overlength.jsonl").write_text(
            "\n".join(json.dumps(d, ensure_ascii=False) for d in filt["dropped"]),
            encoding="utf-8")

    summary = summarize(jobs, formats, levels)
    summary["length_filter"] = filt["stats"]
    summary["meta"] = {
        "n_jobs": len(jobs), "formats": formats, "levels": levels,
        "elapsed_s": round(time.time() - t0, 1),
        "max_model_len": args.max_model_len, "budget": budget,
        "mode": ("fake" if args.fake else "serve" if args.serve
                 else "hf" if args.hf else "vllm"),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print_report(summary, formats, levels)
    print(f"\n结果目录：{out_dir}")
    print("  predictions.jsonl          逐条预测（含判分状态）")
    print("  metrics.json               汇总 + 配对检验 + 长度过滤统计")
    if filt["dropped"]:
        print("  dropped_overlength.jsonl   因超上下文被剔除的题（配对保护）")


if __name__ == "__main__":
    main()
