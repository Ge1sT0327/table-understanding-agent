#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境自检：确认驱动 / PyTorch / CUDA runtime / vLLM / 依赖包 是否就绪，
并给出 Qwen2.5-7B 在 24GB 卡上的显存预算估算与推荐启动参数。

用法：
    python scripts/check_env.py
    python scripts/check_env.py --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct

设计原则：
  * 只用标准库 + 选装库；缺包不崩，标 [缺] 即可。
  * 结论区直接给出"能不能开工"和"下一步怎么修"。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

OK, WARN, BAD, NA = "√", "△", "×", "·"
results = []


def rec(level, item, detail=""):
    results.append((level, item, detail))
    print(f"  [{level}] {item:<22s} {detail}")


def run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return ""


# ---------------------------------------------------------------- 1. GPU / 驱动
def section_gpu():
    print("\n[1] GPU 与驱动")
    if shutil.which("nvidia-smi") is None:
        rec(BAD, "nvidia-smi", "未找到，说明不在 NVIDIA 环境或容器未挂载 GPU")
        return None
    out = run("nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version "
              "--format=csv,noheader")
    if not out:
        rec(BAD, "nvidia-smi", "执行失败")
        return None
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    name = parts[0]
    total_mb = float(re.sub(r"[^\d.]", "", parts[1]) or 0)
    used_mb = float(re.sub(r"[^\d.]", "", parts[2]) or 0)
    driver = parts[3]
    rec(OK, "GPU 型号", name)
    rec(OK, "显存", f"总 {total_mb/1024:.1f} GB / 已用 {used_mb/1024:.1f} GB")
    rec(OK, "驱动版本", driver)

    # 驱动支持的最高 CUDA
    raw = run("nvidia-smi")
    m = re.search(r"CUDA Version:\s*([\d.]+)", raw)
    drv_cuda = m.group(1) if m else "未知"
    if drv_cuda != "未知":
        major = int(drv_cuda.split(".")[0])
        lvl = OK if major >= 12 else WARN
        rec(lvl, "驱动支持 CUDA", f"{drv_cuda}（这决定能装哪一档 torch/vLLM）")
    else:
        drv_cuda = None
    return dict(name=name, total_gb=total_mb / 1024,
                used_gb=used_mb / 1024, driver=driver, drv_cuda=drv_cuda)


# ---------------------------------------------------------------- 2. PyTorch
def section_torch():
    print("\n[2] PyTorch")
    try:
        import torch
    except Exception as e:
        rec(BAD, "torch", f"未安装或导入失败：{type(e).__name__}")
        return None
    rec(OK, "torch 版本", torch.__version__)
    rec(OK, "torch 内置 CUDA", str(torch.version.cuda))
    avail = torch.cuda.is_available()
    rec(OK if avail else BAD, "cuda.is_available()", str(avail))
    if avail:
        cap = torch.cuda.get_device_capability(0)
        sm = f"sm_{cap[0]}{cap[1]}"
        rec(OK, "计算能力", f"{sm}（4090 应为 sm_89）")
        try:
            bf16 = torch.cuda.is_bf16_supported()
        except Exception:
            bf16 = False
        rec(OK if bf16 else BAD, "bfloat16 支持",
            f"{bf16}（本实验必须为 True，否则 --dtype 要改 float16）")
        rec(NA, "device 0", torch.cuda.get_device_name(0))
    return torch


# ---------------------------------------------------------------- 3. vLLM
def section_vllm():
    print("\n[3] vLLM")
    try:
        import vllm
        rec(OK, "vllm 版本", vllm.__version__)
    except Exception as e:
        rec(BAD, "vllm", f"未安装或导入失败：{type(e).__name__}")
        return None
    # vLLM 与 torch 的匹配关系：从包元数据读其 pin
    try:
        from importlib.metadata import requires
        reqs = requires("vllm") or []
        pins = [r for r in reqs if r.lower().startswith("torch")]
        if pins:
            rec(NA, "vllm 要求 torch", pins[0])
    except Exception:
        pass
    return True


# ---------------------------------------------------------------- 4. 业务依赖
def section_deps():
    print("\n[4] 业务依赖")
    need = [
        ("transformers", "transformers"), ("pandas", "pandas"),
        ("openpyxl", "openpyxl"), ("lxml", "lxml"),
        ("bs4", "beautifulsoup4"), ("openai", "openai"),
        ("yaml", "pyyaml"), ("tqdm", "tqdm"), ("scipy", "scipy"),
        ("numpy", "numpy"),
    ]
    miss = []
    for mod, pkg in need:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            rec(OK, pkg, str(ver))
        except Exception:
            rec(BAD, pkg, "未安装")
            miss.append(pkg)
    return miss


# ---------------------------------------------------------------- 5. 显存预算
# Qwen2.5-7B-Instruct: 28 层, GQA 4 个 KV 头, head_dim=128, bf16
KV_BYTES_PER_TOKEN = 2 * 28 * 4 * 128 * 2          # K 和 V，2 字节/元素
WEIGHT_GB = 15.2                                    # bf16 权重实测约 15.2GB


def section_mem(gpu, max_len=32768, util=0.90):
    print("\n[5] 显存预算估算（Qwen2.5-7B-Instruct, bf16）")
    if not gpu:
        rec(NA, "估算", "无 GPU 信息，跳过")
        return None
    budget = gpu["total_gb"] * util
    kv_gb = KV_BYTES_PER_TOKEN * max_len / (1024 ** 3)
    need_gb = WEIGHT_GB + kv_gb
    rec(NA, "权重(bf16)", f"{WEIGHT_GB:.1f} GB")
    rec(NA, f"KV cache @ {max_len} tok",
        f"{kv_gb:.2f} GB（{KV_BYTES_PER_TOKEN/1024:.0f} KB/token）")
    rec(NA, f"预算(显存×{util})", f"{budget:.1f} GB")
    slack = budget - need_gb
    rec(OK if slack > 1.0 else WARN, "余量", f"{slack:+.1f} GB（留给激活与 CUDA 图）")
    return slack


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="模型目录，用于推断 tokenizer/配置")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    print("=" * 62)
    print("表格理解智能体 — 实验环境自检")
    print("=" * 62)

    gpu = section_gpu()
    torch = section_torch()
    section_vllm()
    miss = section_deps()
    section_mem(gpu)

    # ---------- 模型目录 ----------
    if args.model:
        print("\n[6] 模型目录")
        if os.path.isdir(args.model):
            files = os.listdir(args.model)
            rec(OK, "目录存在", args.model)
            need_any = any(f.endswith(".safetensors") or f.endswith(".bin") for f in files)
            rec(OK if need_any else BAD, "权重文件", "找到 safetensors/bin" if need_any
                else "未找到权重文件，可能下载不完整")
            rec(OK if "config.json" in files else BAD, "config.json",
                "存在" if "config.json" in files else "缺失")
            cfg = os.path.join(args.model, "config.json")
            if os.path.exists(cfg):
                with open(cfg, encoding="utf-8") as f:
                    c = json.load(f)
                rec(NA, "模型类型", c.get("model_type", "?"))
                rec(NA, "最大位置编码",
                    str(c.get("max_position_embeddings", "?")))
        else:
            rec(BAD, "目录不存在", args.model)

    # ---------- 结论 ----------
    print("\n" + "=" * 62)
    bad = [r for r in results if r[0] == BAD]
    warn = [r for r in results if r[0] == WARN]
    print("结论")
    print("=" * 62)
    if not bad and not warn:
        print("√ 环境就绪，可以开始跑实验。")
    else:
        for lvl, item, detail in bad + warn:
            print(f"  [{lvl}] {item}: {detail}")
        if miss:
            print(f"\n  补齐依赖：pip install {' '.join(miss)}")
        if any(r[1] == "torch" and r[0] == BAD for r in results):
            print("\n  torch 未就绪 —— 不要单独装 torch，直接：")
            print("    pip install vllm        # 由它带入匹配的 torch")

    print("\n推荐启动参数（生成用）：")
    print("  vllm serve <模型目录> --served-model-name qwen7b \\")
    print("      --dtype bfloat16 --max-model-len 32768 \\")
    print("      --gpu-memory-utilization 0.90 --enforce-eager --port 8000")
    print("离线批量评测用同一套权重，见 scripts/smoke_test.py 的 --offline 模式。")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([{"level": a, "item": b, "detail": c} for a, b, c in results],
                      f, ensure_ascii=False, indent=2)
        print(f"\n已写入 {args.json_out}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
