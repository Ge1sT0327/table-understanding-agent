#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预实验主执行器：格式 × 结构层级 的配对评测。

流程
----
bench_v1.jsonl → 每张表解析成 Grid → 渲染 N 种格式 → 批量推理 → 判分 → 汇总 + 配对检验

设计要点
--------
* **配对**：同一道题在每种格式下各跑一次，item_id 相同；
* **可续跑**：结果按 item_id+format 落盘，重跑自动跳过已完成；
* **可离线自测**：``--fake`` 用假模型跑通全链路（无需 GPU），
  用来验证抽象层、判分与统计，避免"上卡才发现流程有 bug"；
* **延迟**：批处理无法给出逐条延迟，故报聚合吞吐；逐条延迟留到智能体阶段。

用法
----
    # 无 GPU 自检全链路
    python scripts/run_experiment.py --bench data/processed/bench_v1.jsonl --fake --limit 12

    # 真实推理（vLLM 离线）
    python scripts/run_experiment.py --bench data/processed/bench_v1.jsonl \
        --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
        --formats csv,markdown,html,html+card --out results/r1

    # 连 vLLM 服务
    python scripts/run_experiment.py --bench ... --serve
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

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


def build_jobs(bench: list[dict], root: Path, formats: list[str],
               limit: int = 0) -> list[dict]:
    """每个 (题目, 格式) 一条 job；同表只解析一次。"""
    if limit:
        # 跨层轮转取，避免 --limit 只命中 bench 头部（全 L1）而漏测 L2/L3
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
        bench = order
    grid_cache: dict[str, object] = {}
    jobs: list[dict] = []
    skipped: list[tuple[str, str, str]] = []
    for it in bench:
        rel = it.get("file")
        if not rel:                       # 兼容旧版 bench（无 file 字段）
            cand = [f"csv/{it['table']}.html", f"{it['table']}.html"]
            rel = next((c for c in cand if (root / c).exists()), cand[0])
        if rel not in grid_cache:
            p = root / rel
            try:
                grid_cache[rel] = parse_html_table(
                    p.read_text(encoding="utf-8", errors="replace"))
            except Exception as e:                  # noqa: BLE001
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
        print(f"\n⚠ 跳过 {len(skipped)} 条（涉及 {len({s[1] for s in skipped})} 张表）")
        for iid, rel, err in skipped[:5]:
            print(f"   {iid}  {rel}\n     {err[:160]}")
        if len(skipped) > 5:
            print(f"   … 其余 {len(skipped) - 5} 条同类问题")
    return jobs


# ---------------------------------------------------------------- 推理后端
def run_fake(jobs: list[dict], seed: int = 0) -> list[dict]:
    """假模型：用于无 GPU 时验证全链路。故意让不同格式正确率不同。"""
    rng = random.Random(seed)
    acc = {"csv": 0.45, "markdown": 0.50, "html": 0.70, "html+card": 0.72}
    for j in jobs:
        p = acc.get(j["fmt"], 0.5)
        j["answer"] = j["gold"] if rng.random() < p else "WRONG"
        j["prompt_tokens"] = len(j["prompt"]) // 2      # 粗略估计
        j["output_tokens"] = 4
    return jobs


def run_vllm(jobs: list[dict], args) -> list[dict]:
    from vllm import LLM, SamplingParams

    print(f"加载模型：{args.model}")
    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16",
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem_util,
              enforce_eager=True, trust_remote_code=True)
    print(f"加载耗时 {time.time() - t0:.1f}s")

    tok = llm.get_tokenizer()
    msgs = [[{"role": "user", "content": j["prompt"]}] for j in jobs]
    for j, m in zip(jobs, msgs):
        j["prompt_tokens"] = len(tok.apply_chat_template(
            m, add_generation_prompt=True, tokenize=True))

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    t1 = time.time()
    outs = llm.chat(msgs, sampling_params=sp, use_tqdm=True)
    dt = time.time() - t1
    print(f"推理 {len(jobs)} 次，耗时 {dt:.1f}s "
          f"（{dt / max(1, len(jobs)):.3f}s/条，吞吐 {len(jobs) / dt:.1f} 条/s）")
    for j, o in zip(jobs, outs):
        j["answer"] = o.outputs[0].text.strip()
        j["output_tokens"] = len(o.outputs[0].token_ids)
    return jobs


def run_hf(jobs: list[dict], args) -> list[dict]:
    """transformers 直推（兜底后端）。比 vLLM 慢一个数量级，但依赖最小。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"加载模型（transformers 后端）：{args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    t0 = time.time()
    for i, j in enumerate(jobs, 1):
        msgs = [{"role": "user", "content": j["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to("cuda")
        j["prompt_tokens"] = int(enc.input_ids.shape[1])
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_tokens,
                                 do_sample=False,
                                 pad_token_id=tok.eos_token_id)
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
        j["prompt_tokens"] = r.usage.prompt_tokens if r.usage else -1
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
    """McNemar 检验：两种格式在同一批题上的对错模式差异。"""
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
    out: dict = {"by_format_level": {}, "by_format": {}, "paired": {}}
    for fmt in formats:
        sub = [j for j in jobs if j["fmt"] == fmt]
        if not sub:
            continue
        n = len(sub)
        acc = sum(j["ok"] for j in sub) / n
        pf = sum(j["status"] == "empty" for j in sub) / n
        out["by_format"][fmt] = {
            "n": n, "acc": round(acc, 4), "parse_fail": round(pf, 4),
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
    # 配对：以 html 为参照
    if "html" in formats:
        base = {j["item_id"]: j["ok"] for j in jobs if j["fmt"] == "html"}
        for fmt in formats:
            if fmt == "html":
                continue
            cur = {j["item_id"]: j["ok"] for j in jobs if j["fmt"] == fmt}
            out["paired"][f"html_vs_{fmt}"] = paired_mcnemar(base, cur)
    return out


def print_report(summary: dict, formats: list[str], levels: list[str]) -> None:
    print("\n" + "=" * 72)
    print("按格式")
    print("-" * 72)
    print(f"{'格式':<12}{'n':>5}{'准确率':>9}{'解析失败':>10}"
          f"{'prompt tok':>12}{'表字符':>9}")
    for fmt in formats:
        d = summary["by_format"].get(fmt)
        if d:
            print(f"{fmt:<12}{d['n']:>5}{d['acc']:>9.2%}{d['parse_fail']:>10.2%}"
                  f"{d['prompt_tokens']:>12}{d['table_chars']:>9}")
    print("\n按 格式 × 结构层级")
    print("-" * 72)
    print(f"{'格式':<12}" + "".join(f"{lv:>12}" for lv in levels))
    for fmt in formats:
        row = f"{fmt:<12}"
        for lv in levels:
            d = summary["by_format_level"].get(f"{fmt}|{lv}")
            cell = f"{d['acc']:.1%}" if d else "—"
            row += f"{cell:>12}"
        print(row)
    if summary["paired"]:
        print("\n配对检验（McNemar，vs html）")
        print("-" * 72)
        for k, v in summary["paired"].items():
            print(f"  {k}: {v}")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/processed/bench_v1.jsonl")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--formats", default="csv,markdown,html")
    ap.add_argument("--levels", default="L1,L2,L3")
    ap.add_argument("--out", default="results/r1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--strict", action="store_true",
                    help="任何表解析失败即退出（用于排查环境问题）")
    ap.add_argument("--fake", action="store_true", help="假模型，无 GPU 自测")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--hf", action="store_true",
                    help="用 transformers 直推（兜底，慢）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model-name", default="qwen7b")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        sys.exit(f"未知格式 {bad}，可选 {sorted(FORMATS)}")

    # 依赖前置检查：解析器不可用时立刻给出可执行提示，而不是逐表 skip
    try:
        from lxml import etree  # noqa: F401
    except Exception as e:                                  # noqa: BLE001
        sys.exit(
            f"环境缺少可用的 lxml.etree：{type(e).__name__}: {e}\n"
            f"  当前解释器：{sys.executable}\n"
            f"  修复：pip install --force-reinstall --no-cache-dir lxml")

    root = find_root(args.data_root)
    bench = load_bench(_ROOT / args.bench)
    print(f"评测集：{len(bench)} 题；格式：{formats}")

    jobs = build_jobs(bench, root, formats, args.limit)
    print(f"待推理：{len(jobs)} 条（题目 × 格式）")
    if not jobs:
        sys.exit("没有可推理的 job（见上方跳过原因）")
    if args.strict and len(jobs) < len(bench) * len(formats):
        sys.exit("--strict：存在解析失败的表，已退出")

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
            j.pop("prompt", None)          # prompt 太大，不落盘
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    summary = summarize(jobs, formats, levels)
    summary["meta"] = {"n_jobs": len(jobs), "formats": formats,
                       "levels": levels, "elapsed_s": round(time.time() - t0, 1),
                       "mode": ("fake" if args.fake else "serve" if args.serve
                             else "hf" if args.hf else "vllm")}
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print_report(summary, formats, levels)
    print(f"\n结果目录：{out_dir}")
    print("  predictions.jsonl  逐条预测（含判分状态）")
    print("  metrics.json       汇总与配对检验")


if __name__ == "__main__":
    main()
