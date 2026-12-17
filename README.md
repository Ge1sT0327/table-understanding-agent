# 表格理解智能体 —— 毕设实验仓库

课题：**基于 LLMs 的表格理解智能体设计与评测关键技术研究**
环境基线：AutoDL · RTX 4090 24GB · Qwen2.5-7B-Instruct（bf16）· vLLM 0.8.5 · PyTorch 2.6.0+cu124 · transformers 4.51.3 · Python 3.10

按周次组织，各周代码相互独立、彼此无 import 依赖：

```
.
├── README.md          # 本文件：总览与索引
├── week1/             # 第 1 周：表格解析 / 四格式序列化 / 格式敏感性预实验（tabagent 包）
│   ├── README.md      # 第 1 周详细说明（技术选型、AutoDL 搭建、代码结构）
│   ├── src/tabagent/  # 解析、序列化、判分（唯一真相源 Grid）
│   ├── scripts/       # 解析验证 / 分层抽样 / 推理执行 / 结果分析 / 环境自检
│   ├── tests/         # 34 项契约测试
│   └── figures/       # 调研报告用图（研究脉络等）
├── week2/             # 第 2 周：判分口径复核材料（无代码，仅 CSV）
│   ├── metrics.csv    # 四种表示的原评分 vs 保守评分
│   ├── pairs.csv      # 配对差值与置信区间
│   ├── numeric_review.csv  # 58 条数值判分复核
│   └── cases30.csv    # 30 道定向对照案例
└── week3/             # 第 3 周：单步工具调用实验包（wtq_steps，自包含）
    ├── START_HERE.md  # 上机步骤与指标说明
    ├── HANDOFF.md     # 阶段 A/B/C 交接书
    ├── run.py         # 执行器（check / w3 / w4）
    ├── tools_table.py # lookup / filter 工具与 clean 归一化
    ├── test_runner.py # 8 项单元测试
    ├── manifest.json  # sha256 校验清单（防改包）
    ├── 阶段A_自检报告.md
    └── data/          # grids.json / jobs.jsonl / references.jsonl（24 题、23 表）
```

## 各周进展

| 周次 | 内容 | 状态 | 入口 |
|---|---|---|---|
| 第 1 周 | 文献调研 + 环境搭建 + 解析验证 + 格式敏感性预实验（450 题 × 4 格式 = 1800 次） | 完成 | `week1/` |
| 第 2 周 | 判分口径复核（原评分 vs 保守评分），无新 GPU 工作 | 完成 | `week2/` |
| 第 3 周 | 单步工具调用实验：24 题 × 2 格式 = 48 次（固定工具类型，测参数抽取） | 代码与自检就绪，待 GPU 运行 | `week3/` |
| 第 4 周 | 12 题 × 2 格式 × 2 方法（direct vs agent）= 48 题级运行 | 题集已锁定，**未运行** | `week3/run.py w4` |

---

## 第 1 周：格式敏感性预实验（`week1/`）

- 数据：WTQ 2108 张表全部解析成功（100%、往返一致）；按结构复杂度分层 L1 1499 / L2 66 / L3 543；可用题目 22012，按层各抽 150 题。
- 设计：同一批 450 题在 CSV / Markdown / HTML / HTML+结构卡片 四种表示下各推理一次（配对，共 1800 次）；提示词只有表格槽位不同。
- 结果：

| 格式 | 准确率 | prompt token | 相对成本 |
|---|---|---|---|
| CSV | 51.33% | 1031 | 1.00× |
| Markdown | 51.33% | 1180 | 1.15× |
| HTML | 54.89% | 1897 | 1.84× |
| HTML+结构卡片 | 55.11% | 2081 | 2.02× |

- 结论：整体格式差异小（最大 3.8pp）而成本近翻倍；分层后方向相反（HTML−CSV：L1 −3.3pp、L2 +8.0pp、L3 +6.0pp）；结构卡片无增量（p=1.0，token +9.7%）→ 主实验弃用；计数题四种格式均仅 32.5%–38.3%，是共同瓶颈，需靠确定性工具解决。

详细说明与运行命令见 [`week1/README.md`](week1/README.md)。

## 第 2 周：判分口径复核（`week2/`）

用第 1 周旧预测做离线复核，不涉及 GPU。原评分与保守评分并列保留，**保守分不是官方分**。

| 格式 | 原评分 | 保守评分 |
|---|---|---|
| CSV | 51.33% | 47.78% |
| Markdown | 51.33% | 48.89% |
| HTML | 54.89% | 51.78% |
| HTML+结构卡片 | 55.11% | 52.44% |

重点案例：`L2-0015`（"至少 50 万"该用 `ge` 而非 `gt`）、`L3-0020`（`1st*` 脚注星号）、`L1-0014`（"有 helipads"该用 `gt 0` 而非 `ge 0`）。

## 第 3 周：单步工具调用实验（`week3/`）

自包含实验包，不依赖 `week1/`，不需要安装本仓库、不需要重新下载 WTQ。

- 题集：24 道 training 题、23 张表（`L2-0017` 与 `L2-0083` 共用一张表），每层 8 题 = 4 道定位（lookup）+ 4 道筛选（filter）。
- 输入：每题分别以 HTML 与 Markdown 各跑一次（共 48 条）；两份提示只换表格，同一题的工具类型由固定指令给出（不给坐标、不给目标值）。
- 输出与判分：模型输出 JSON 动作，程序执行查表/计数并判分——`json_ok` / `exec_ok` / `args_ok`（规范参数）/ `evidence_ok`（行集或坐标）/ `answer_ok`，另列 `right_answer_wrong_evidence`。
- 指标口径：`summary.csv` 中 `task=all` 每行分母 24，`lookup`/`filter` 各 12；无效输出保留在分母、不重试；每题占 4.17pp，配对结果只作描述。

上机（AutoDL，详见 `week3/START_HERE.md`）：

```bash
cd /root/autodl-tmp && source /root/miniconda3/etc/profile.d/conda.sh && conda activate tabenv
mkdir -p pilot_r1 && unzip -n WTQ_AutoDL_W3_W4.zip -d pilot_r1 && cd pilot_r1/wtq_steps
python run.py check          # PASS | W3: 48 and W4: 48 reference replays. NO MODEL RESULTS.
python test_runner.py        # Ran 8 tests ... OK
python run.py w3 --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct --out w3_r1
```

**当前状态**：阶段 A 自检已完成（见 `week3/阶段A_自检报告.md`）——数据自洽（24/23/48/三层各 8、参考动作 24/24 复算一致）、模型输入无答案泄露、与第 1 周环境兼容、`run.py check` 与 8 项单测在本机 CPU 通过；**尚无真实 GPU 结果**，待上机后回传 `w3_r1.zip`。

## 第 4 周预案（未运行）

`python run.py w4 --model ... --out w4_r1`：12 道题（每层 2 定位 + 2 筛选，题集已提前固定）× 2 表示 × 2 方法（direct / agent） = 48 个题级运行；智能体组最多 3 次工具尝试 + 1 次最终回答。**只有第 3 周结果看过之后才执行。**

---

## 环境基线（AutoDL）

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate tabenv
python -c "import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__)"
# 期望：2.6.0+cu124 0.8.5 4.51.3
```

模型权重：`/root/autodl-tmp/models/Qwen2.5-7B-Instruct`；WTQ 数据：`/root/autodl-tmp/data/WikiTableQuestions`。

## 数据来源与许可

- 表格与问答来自 **WikiTableQuestions**（Pasupat & Liang, 2015）：<https://github.com/ppasupat/WikiTableQuestions>，数据及其改编部分采用 **CC BY-SA 4.0**（<https://creativecommons.org/licenses/by-sa/4.0/>）。
- `week3/data/` 与 `week2/` 是在 WTQ 之上的表示转换、训练子集选取与参考动作标注，未改动原始数据集。
- WTQ 原始表格（2108 张，约 100MB）与模型权重不随本仓库分发，请按 `week1/README.md` 自行下载。

## 关于目录调整与校验

- 原仓库根目录的第 1 周代码已整体移入 `week1/`；`week1/` 内相对路径不变（`tests/`、`scripts/`、`src/` 仍相对该目录）。
- `week3/` 为原实验包 `WTQ_AutoDL_W3_W4.zip` 的主体（代码、数据、提示、评分均**逐字节原样**）；仅 `START_HERE.md` 中一处 `week2/` 相对路径随目录布局改为 `../week2/`（该文件不在 manifest 校验范围内）。
- `week2/` 为原包内 `wtq_steps/week2/` 的四份复核 CSV。
- `week3/manifest.json` 仍对 `run.py`、`tools_table.py`、`data/grids.json`、`data/jobs.jsonl`、`data/references.jsonl` 做 sha256 校验；`.gitattributes` 对 `week3/**`、`week2/**` 关闭了换行归一化（`-text`），避免 CRLF→LF 导致 manifest 失配。
- 实验包上机运行仍使用原始 `WTQ_AutoDL_W3_W4.zip`（`week3/` 与之一致，可直接替代）。
