#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""冒烟测试（第 0 号实验）：验证「HTML → Grid → 四种序列化 → 问答 → 判分」全链路。

与 v1 的区别
-------------
序列化不再硬编码字符串，而是走 :mod:`tabagent` 的真实代码路径；
判分走 :func:`tabagent.normalize.check`。这样才能保证冒烟测的是
"正式实验要用的那条链路"。

用法
----
    # 只验证数据链路，不需要 GPU / 模型（本机就能跑）
    python scripts/smoke_test.py --dry-run

    # 离线批量（主实验同款后端）
    python scripts/smoke_test.py --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct

    # 服务模式（先 vllm serve 起服务）
    python scripts/smoke_test.py --serve
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 未 pip install -e . 时也能 import：把 src 加进来
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tabagent.grid import parse_html_table                      # noqa: E402
from tabagent.normalize import check                            # noqa: E402
from tabagent.serialize import FORMATS, render                  # noqa: E402

# ==============================================================
# 演示表：L3（表头 colspan 两组 + 表体 rowspan），由 HTML 作为唯一来源
# 标准答案：Q1=240  Q2=410  Q3=华东
# ==============================================================
SAMPLE_HTML = """<table>
  <tr><th rowspan="2">大区</th><th rowspan="2">区域</th>
      <th colspan="2">2023</th><th colspan="2">2024</th></tr>
  <tr><th>收入</th><th>成本</th><th>收入</th><th>成本</th></tr>
  <tr><td rowspan="2">北方区</td><td>华北</td><td>120</td><td>80</td><td>150</td><td>95</td></tr>
  <tr><td>华东</td><td>200</td><td>130</td><td>240</td><td>150</td></tr>
  <tr><td>南方区</td><td>华南</td><td>90</td><td>70</td><td>110</td><td>85</td></tr>
</table>"""

QUESTIONS = [
    ("Q1 列检索", "2024 年华东区的收入是多少？", "240"),
    ("Q2 聚合", "2023 年三个区域的收入合计是多少？", "410"),
    ("Q3 行检索", "2024 年成本最高的区域是哪个？", "华东"),
]

PROMPT = """你是一名表格分析助手。下面是一张表格：

{table}

请根据表格回答问题。只输出最终答案，不要解释。

问题：{question}
答案："""


def build_jobs(fmts: list[str]) -> list[dict]:
    grid = parse_html_table(SAMPLE_HTML)
    jobs: list[dict] = []
    for fmt in fmts:
        table_text = render(fmt, grid)
        for qid, q, gold in QUESTIONS:
            jobs.append(dict(fmt=fmt, qid=qid, question=q, gold=gold,
                             prompt=PROMPT.format(table=table_text, question=q),
                             table_chars=len(table_text)))
    return jobs


# ---------------------------------------------------------------- dry run
def run_dry(jobs: list[dict]) -> None:
    grid = parse_html_table(SAMPLE_HTML)
    print(f"表结构：{grid!r}")
    print(f"复合列名：{grid.column_names()}")
    print(f"分层判定：{grid.structure_level()}（应为 L3）")
    print(f"\n{'格式':<11}{'字符数':>8}{'相对CSV':>10}")
    base = None
    for fmt in FORMATS:
        n = len(render(fmt, grid))
        base = base or n
        print(f"{fmt:<11}{n:>8}{n / base:>9.2f}x")
    print(f"\n共 {len(jobs)} 个待推理 prompt，链路自检通过（未调用模型）。")


# ---------------------------------------------------------------- 离线模式
def run_offline(args, jobs: list[dict]) -> list[dict]:
    from vllm import LLM, SamplingParams

    print(f"\n加载模型：{args.model}")
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,
        trust_remote_code=True,
    )
    print(f"加载耗时 {time.time() - t0:.1f}s")

    tok = llm.get_tokenizer()
    msgs = [[{"role": "user", "content": j["prompt"]}] for j in jobs]
    for j, m in zip(jobs, msgs):
        j["prompt_tokens"] = len(
            tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True))

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    t1 = time.time()
    outs = llm.chat(msgs, sampling_params=sp, use_tqdm=False)
    dt = time.time() - t1
    print(f"推理 {len(jobs)} 次，耗时 {dt:.1f}s（{dt / len(jobs):.2f}s/次）")

    for j, o in zip(jobs, outs):
        j["answer"] = o.outputs[0].text.strip()
    return jobs


# ---------------------------------------------------------------- 服务模式
def run_serve(args, jobs: list[dict]) -> list[dict]:
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120)
    print(f"\n连接 {args.base_url}（model={args.served_model_name}）")
    t0 = time.time()
    for j in jobs:
        r = client.chat.completions.create(
            model=args.served_model_name,
            messages=[{"role": "user", "content": j["prompt"]}],
            temperature=0.0, top_p=1.0, max_tokens=args.max_tokens,
        )
        j["answer"] = (r.choices[0].message.content or "").strip()
        j["prompt_tokens"] = r.usage.prompt_tokens if r.usage else -1
    print(f"完成 {len(jobs)} 次请求，耗时 {time.time() - t0:.1f}s")
    return jobs


# ---------------------------------------------------------------- 报告
def report(jobs: list[dict], dump: str) -> None:
    print("\n" + "=" * 76)
    print(f"{'格式':<11}{'题号':<12}{'gold':<7}{'输出':<24}{'ptok':>6}  判定")
    print("-" * 76)
    for j in jobs:
        r = check(j.get("answer", ""), j["gold"])
        ans = (j.get("answer") or "").replace("\n", " ")[:22]
        print(f"{j['fmt']:<11}{j['qid']:<12}{j['gold']:<7}{ans:<24}"
              f"{j.get('prompt_tokens', -1):>6}  {r.status}"
              f"{'' if r.ok else ' ✗'}")

    print("-" * 76)
    print(f"{'格式':<11}{'答对/总数':<12}{'平均 prompt token':>18}")
    for fmt in dict.fromkeys(j["fmt"] for j in jobs):
        sub = [j for j in jobs if j["fmt"] == fmt]
        ok = sum(check(j.get("answer", ""), j["gold"]).ok for j in sub)
        tok = [j.get("prompt_tokens", 0) for j in sub]
        print(f"{fmt:<11}{ok}/{len(sub):<10}{sum(tok) / len(tok):>18.0f}")

    print("\n判读：")
    print("  1) 三种格式都应答对 3 题 —— 否则先查链路，不要放量。")
    print("  2) 对比平均 prompt token：这是『结构显式度的成本』。")
    print("  3) 答案不一致的样本记进失败案例库，预实验要用。")

    if dump:
        os.makedirs(os.path.dirname(dump) or ".", exist_ok=True)
        with open(dump, "w", encoding="utf-8") as f:
            json.dump(jobs, f, ensure_ascii=False, indent=2)
        print(f"\n明细已写入 {dump}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--formats", default="csv,markdown,html")
    ap.add_argument("--dry-run", action="store_true",
                    help="只验证数据链路，不调用模型（无需 GPU）")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model-name", default="qwen7b")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--dump", default="results/smoke_test.json")
    args = ap.parse_args()

    fmts = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in fmts if f not in FORMATS]
    if bad:
        sys.exit(f"未知格式 {bad}，可选 {sorted(FORMATS)}")

    jobs = build_jobs(fmts)
    print(f"{len(fmts)} 格式 × {len(QUESTIONS)} 题 = {len(jobs)} 次推理")

    if args.dry_run:
        run_dry(jobs)
        return

    jobs = run_serve(args, jobs) if args.serve else run_offline(args, jobs)
    report(jobs, "" if args.dry_run else args.dump)


if __name__ == "__main__":
    main()
