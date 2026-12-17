#!/usr/bin/env bash
# ==============================================================
# AutoDL 环境一键搭建（RTX 4090 24GB / Qwen2.5-7B-Instruct）
#
# 用法：
#   bash scripts/setup_autodl.sh                  # 环境 + 依赖 + 自检
#   bash scripts/setup_autodl.sh --with-model     # 再加：下载模型
#   bash scripts/setup_autodl.sh --with-data      # 再加：下载数据集
#   bash scripts/setup_autodl.sh --all            # 全都要
# ==============================================================
set -euo pipefail

# ---------- 定位仓库根目录（允许从任意目录调用）----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
echo "仓库根目录：${REPO_ROOT}"

ENV_NAME="${ENV_NAME:-tabenv}"
PY_VER="${PY_VER:-3.10}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/data}"
MODEL_DIR="${MODEL_DIR:-/root/autodl-tmp/models/Qwen2.5-7B-Instruct}"
PIP_MIRROR="${PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"

WITH_MODEL=0; WITH_DATA=0
for arg in "$@"; do
  case "${arg}" in
    --with-model) WITH_MODEL=1 ;;
    --with-data)  WITH_DATA=1 ;;
    --all)        WITH_MODEL=1; WITH_DATA=1 ;;
    *) echo "未知参数：${arg}"; exit 2 ;;
  esac
done

# ---------- 0. GPU 与驱动 ----------
echo
echo "=========== 0. GPU 与驱动 ==========="
# 注意：set -o pipefail 下 `cmd | head` 会因 SIGPIPE 让脚本退出，
#       这里统一走 --query-gpu 或加 `|| true` 保护。
nvidia-smi --query-gpu=name,memory.total,driver_version \
           --format=csv,noheader 2>/dev/null || echo "（未检测到 GPU，可能处于无卡模式）"
nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9.]+' || true

# ---------- 1. conda 环境 ----------
echo
echo "=========== 1. conda 环境 (python ${PY_VER}) ==========="
if ! command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /root/miniconda3/etc/profile.d/conda.sh
fi
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "环境 ${ENV_NAME} 已存在，跳过创建"
else
  conda create -y -n "${ENV_NAME}" python="${PY_VER}"
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
echo "python: $(python -V 2>&1)  ->  $(which python)"

# ---------- 2. pip 源 ----------
echo
echo "=========== 2. pip 源 ==========="
python -m pip config set global.index-url "${PIP_MIRROR}"
python -m pip config set global.trusted-host "$(echo "${PIP_MIRROR}" | awk -F/ '{print $3}')"
python -m pip config set global.timeout 120
python -m pip config set global.retries 20

# ---------- 3. 依赖 ----------
echo
echo "=========== 3. 安装依赖 ==========="
python -m pip install -U pip wheel setuptools
# torch 由 vllm 带入，不要单独装
python -m pip install -r requirements.txt
python -m pip install -e .          # 以可编辑模式安装 tabagent 包
python -m pip freeze > requirements.lock.txt
echo "已锁定依赖到 requirements.lock.txt（进仓库，换实例时用它复原）"

# ---------- 4. 模型 ----------
if [[ ${WITH_MODEL} -eq 1 ]]; then
  echo
  echo "=========== 4. 下载模型 ==========="
  mkdir -p "$(dirname "${MODEL_DIR}")"
  python -m pip install -q modelscope
  if [[ -d "${MODEL_DIR}" ]]; then
    echo "模型已存在，跳过：${MODEL_DIR}"
  else
    # ModelScope 是国内源，不要开 network_turbo
    modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir "${MODEL_DIR}"
  fi
  du -sh "${MODEL_DIR}"
fi

# ---------- 5. 数据集 ----------
if [[ ${WITH_DATA} -eq 1 ]]; then
  echo
  echo "=========== 5. 下载数据集 ==========="
  mkdir -p "${DATA_ROOT}" && cd "${DATA_ROOT}"
  # GitHub 需要学术加速；下载完立刻关掉，否则装包会绕路
  # shellcheck disable=SC1091
  source /etc/network_turbo 2>/dev/null || echo "（学术加速不可用，尝试直连）"
  [[ -d WikiTableQuestions ]] || git clone --depth 1 https://github.com/ppasupat/WikiTableQuestions
  [[ -d HiTab ]]              || git clone --depth 1 https://github.com/microsoft/HiTab
  for f in aitqa_questions.jsonl aitqa_tables.jsonl; do
    [[ -f ${f} ]] || curl -fL -O "https://raw.githubusercontent.com/IBM/AITQA/master/raw_data/${f}"
  done
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true
  ls -la "${DATA_ROOT}"
  cd "${REPO_ROOT}"
fi

# ---------- 6. 自检 ----------
echo
echo "=========== 6. 自检 ==========="
python scripts/check_env.py || true
echo
echo "--- 单元测试 ---"
python -m unittest discover -s tests -t tests || true
echo
echo "--- 数据链路（无需 GPU）---"
python scripts/smoke_test.py --dry-run || true

cat <<EOF

=========== 完成 ===========
下次登录先激活环境：
  source "\$(conda info --base)/etc/profile.d/conda.sh" && conda activate ${ENV_NAME}
跑模型冒烟（需切有卡模式）：
  python scripts/smoke_test.py --model ${MODEL_DIR}
EOF
