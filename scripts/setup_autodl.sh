#!/usr/bin/env bash
# ==============================================================
# AutoDL 环境一键搭建（RTX 4090 24GB / Qwen2.5-7B-Instruct）
# 用法：
#   bash scripts/setup_autodl.sh                # 只建环境
#   bash scripts/setup_autodl.sh --with-model   # 建环境 + 下模型
# ==============================================================
set -euo pipefail

ENV_NAME="${ENV_NAME:-tabenv}"
PY_VER="${PY_VER:-3.11}"
MODEL_DIR="/root/autodl-tmp/models/Qwen2.5-7B-Instruct"
WITH_MODEL=0
[[ "${1:-}" == "--with-model" ]] && WITH_MODEL=1

echo "=========== 0. 检查 GPU 与驱动 ==========="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "驱动支持的最高 CUDA 版本见下面这行（右上角 CUDA Version）："
nvidia-smi | head -n 4 | tail -n 2

echo
echo "=========== 1. 建 conda 环境 (python ${PY_VER}) ==========="
# AutoDL 的 conda 通常在 /root/miniconda3
if ! command -v conda >/dev/null 2>&1; then
  source /root/miniconda3/etc/profile.d/conda.sh
fi
if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "环境 ${ENV_NAME} 已存在，跳过创建"
else
  conda create -y -n "${ENV_NAME}" python="${PY_VER}"
fi
conda activate "${ENV_NAME}"
python -V
which python

echo
echo "=========== 2. 配置 pip 国内源 ==========="
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set install.trusted-host pypi.tuna.tsinghua.edu.cn

echo
echo "=========== 3. 安装依赖（vLLM 会锁定匹配的 torch） ==========="
python -m pip install -U pip wheel setuptools
# 注意：不单独安装 torch，由 vllm 依赖带入
python -m pip install -r requirements.txt
python -m pip freeze > requirements.lock.txt
echo "已锁定版本到 requirements.lock.txt（进代码仓，换实例时用它复原）"

echo
echo "=========== 4. 下载模型（可选） ==========="
mkdir -p /root/autodl-tmp/models
if [[ ${WITH_MODEL} -eq 1 ]]; then
  source /etc/network_turbo || echo "（学术加速未启用，继续用默认网络）"
  python -m pip install -q modelscope
  if [[ -d "${MODEL_DIR}" ]]; then
    echo "模型已存在，跳过：${MODEL_DIR}"
  else
    modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir "${MODEL_DIR}"
  fi
  du -sh "${MODEL_DIR}"
fi

echo
echo "=========== 5. 环境自检 ==========="
python scripts/check_env.py || true

echo
echo "=========== 完成 ==========="
echo "下次登录后先执行："
echo "  source /root/miniconda3/etc/profile.d/conda.sh && conda activate ${ENV_NAME}"
echo "然后跑冒烟测试："
echo "  python scripts/smoke_test.py --model ${MODEL_DIR}"
