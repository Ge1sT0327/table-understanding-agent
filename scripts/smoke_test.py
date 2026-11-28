#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
冒烟测试（第 0 号实验）：验证「模型加载 → 四种序列化 → 表格问答」全链路是否通。

它顺手用一张带合并单元格的小表，把预实验的第一格结果跑出来：
同一张表 / 同一个问题，只换格式（CSV / Markdown / HTML），看答案与 token 是否变化。

用法：
    # 离线批量模式（推荐，主实验用这套）
    python scripts/smoke_test.py --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct

    # 服务模式（先 vllm serve 起服务，再验证 OpenAI 接口）
    python scripts/smoke_test.py --serve

    # 只跑某个格式
    python scripts/smoke_test.py --formats html
"""
import argparse
import json
import os
import sys
import time

# ==============================================================
# 测试表：既有表头 colspan（2023/2024 各跨 2 列），
#          也有表体 rowspan（"北方区"跨华北/华东两行）——即 L3 复杂表
# 正确答案：Q1=240  Q2=410  Q3=华东
# ==============================================================
ROWS = [  # (大区, 区域, 2023收入, 2023成本, 2024收入, 2024成本)
    ("北方区", "华北", 120, 80, 150, 95),
    ("北方区", "华东", 200, 130, 240, 150),
    ("南方区", "华南", 90, 70, 110, 85),
]
HEAD = ["大区", "区域", "2023_收入", "2023_成本", "2024_收入", "2024_成本"]

QUESTIONS = [
    ("Q1 列检索", "2024 年华东区的收入是多少？", "240"),
    ("Q2 聚合", "2023 年三个区域的收入合计是多少？", "410"),
    ("Q3 行检索", "2024 年成本最高的区域是哪个？", "华东"),
]


# ---------------------------------------------------------------- 四种序列化
def to_csv():
    """合并单元格 fill-forward 展开；多级表头压成单行列名"""
    out = [",".join(HEAD)]
    for r in ROWS:
        out.append(",".join(str(x) for x in r))
    return "\n".join(out)


def to_markdown():
    """同 CSV 的展开规则，用管道表"""
    out = ["| " + " | ".join(HEAD) + " |",
           "|" + "|".join(["---"] * len(HEAD)) + "|"]
    for r in ROWS:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def to_html():
    """保留原生 rowspan/colspan：表头 colspan，表体 rowspan"""
    return """<table>
  <thead>
    <tr><th rowspan="2">大区</th><th rowspan="2">区域</th>
        <th colspan="2">2023</th><th colspan="2">2024</th></tr>
    <tr><th>收入</th><th>成本</th><th>收入</th><th>成本</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="2">北方区</td><td>华北</td><td>120</td><td>80</td><td>150</td><td>95</td></tr>
    <tr><td>华东</td><td>200</td><td>130</td><td>240</td><td>150</td></tr>
    <tr><td>南方区</td><td>华南</td><td>90</td><td>70</td><td>110</td><td>85</td></tr>
  </tbody>
</table>"""


SERIALIZERS = {"csv": to_csv, "markdown": to_markdown, "html": to_html}

PROMPT = """你是一名表格分析助手。下面是一张表格：

{table}

请根据表格回答问题。只输出最终答案，不要解释。

问题：{question}
答案："""


def build_prompts(formats):
    jobs = []
    for fmt in formats:
        table_text = SERIALIZERS[fmt]()
        for qid, q, gold in QUESTIONS:
            jobs.append(dict(fmt=fmt, qid=qid, question=q, gold=gold,
                             table=table_text,
                             prompt=PROMPT.format(table=table_text, question=q)))
    return jobs


# ---------------------------------------------------------------- 离线模式
def run_offline(args, jobs):
    from vllm import LLM, SamplingParams

    print(f"\n加载模型：{args.model}")
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,          # 降非确定性，速度略降但 7B 无感
        trust_remote_code=True,
    )
    print(f"模型加载耗时：{time.time() - t0:.1f}s")

    tok = llm.get_tokenizer()
    msgs = [[{"role": "user", "content": j["prompt"]}] for j in jobs]
    ntok = [len(tok.apply_chat_template(m, add_generation_prompt=True,
                                        tokenize=True)) for m in msgs]
    print(f"prompt token 数：{min(ntok)} ~ {max(ntok)}（共 {len(jobs)} 次推理）")

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    t1 = time.time()
    outs = llm.chat(msgs, sampling_params=sp, use_tqdm=False)
    elapsed = time.time() - t1
    print(f"推理完成：{elapsed:.1f}s（平均 {elapsed / len(jobs):.2f}s/次）")

    for j, o, n in zip(jobs, outs, ntok):
        j["answer"] = o.outputs[0].text.strip()
        j["prompt_tokens"] = n
    return jobs


# ---------------------------------------------------------------- 服务模式
def run_serve(args, jobs):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    print(f"\n连接服务：{args.base_url}（model={args.served_model_name}）")
    t0 = time.time()
    for j in jobs:
        r = client.chat.completions.create(
            model=args.served_model_name,
            messages=[{"role": "user", "content": j["prompt"]}],
            temperature=0.0, top_p=1.0, max_tokens=args.max_tokens,
        )
        j["answer"] = (r.choices[0].message.content or "").strip()
        j["prompt_tokens"] = r.usage.prompt_tokens if r.usage else -1
    print(f"完成 {len(jobs)} 次请求，总耗时 {time.time() - t0:.1f}s")
    return jobs


# ---------------------------------------------------------------- 报告
def report(jobs, args):
    print("\n" + "=" * 78)
    print(f"{'格式':<9}{'题号':<12}{'gold':<7}{'输出':<26}{'prompt_tok':>11}")
    print("-" * 78)
    hit = {}
    for j in jobs:
        ans = j["answer"].replace("\n", " ")[:24]
        ok = j["gold"] in j["answer"]
        hit.setdefault(j["fmt"], []).append(ok)
        print(f"{j['fmt']:<9}{j['qid']:<12}{j['gold']:<7}{ans:<26}{j['prompt_tokens']:>11}")

    print("-" * 78)
    print(f"{'格式':<9}{'答对/总数':<12}{'平均 prompt token':>20}")
    for fmt, flags in hit.items():
        toks = [j["prompt_tokens"] for j in jobs if j["fmt"] == fmt]
        print(f"{fmt:<9}{sum(flags)}/{len(flags):<10}{sum(toks)/len(toks):>20.0f}")

    print("\n判读要点：")
    print("  1) 三种格式都应能答对 Q1/Q2/Q3 —— 否则说明模型或解析链路有问题，先别放量。")
    print("  2) 对比各格式的平均 prompt token：HTML 通常显著更长，这就是『结构显式度的成本』。")
    print("  3) 若 HTML 与 CSV 答案不同，把该样本记进失败案例库，预实验要用。")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump(jobs, f, ensure_ascii=False, indent=2)
        print(f"\n明细已写入 {args.dump}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--formats", default="csv,markdown,html")
    ap.add_argument("--serve", action="store_true", help="改为测试 OpenAI 兼容服务")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model-name", default="qwen7b")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--dump", default="results/smoke_test.json")
    args = ap.parse_args()

    fmts = [f.strip() for f in args.formats.split(",") if f.strip()]
    unknown = [f for f in fmts if f not in SERIALIZERS]
    if unknown:
        sys.exit(f"未知格式：{unknown}，可选：{list(SERIALIZERS)}")

    os.makedirs(os.path.dirname(args.dump) or ".", exist_ok=True)
    jobs = build_prompts(fmts)
    print(f"共 {len(jobs)} 次推理（{len(fmts)} 格式 × {len(QUESTIONS)} 题）")

    jobs = run_serve(args, jobs) if args.serve else run_offline(args, jobs)
    report(jobs, args)


if __name__ == "__main__":
    main()
