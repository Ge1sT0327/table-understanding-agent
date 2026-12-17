# 表格理解智能体 — 实验代码仓

课题：基于 LLMs 的表格理解智能体设计与评测关键技术研究
环境基线：AutoDL · RTX 4090 24GB · Qwen2.5-7B-Instruct（bf16）

> **本目录是第 1 周代码**（原仓库根目录）。文中相对路径均相对本目录；仓库总览见 [`../README.md`](../README.md)。

---

## 一、技术选型（先看这张表）

| 层 | 选型 | 为什么是它 | 为什么不选备选 |
|---|---|---|---|
| **推理/服务框架** | **vLLM** | 支持离线批量 `LLM.generate()` 与服务 `vllm serve` 两种模式，Qwen 系列一等公民；离线批量比服务模式吞吐高 2 倍以上 | 只要 transformers：慢 10–20 倍，2000+ 次推理要跑几小时；TGI 生态窄、对 Qwen 支持滞后；SGLang 部分场景更快但调参成本高，不适合本科毕设 |
| **深度学习底座** | **PyTorch**（由 vLLM 带入，**不要手选**） | vLLM 的 `pyproject.toml` 会把 torch 钉到精确版本，pip 装 vllm 时自动匹配 | 手动 `pip install torch` 再装 vllm = 版本冲突第一来源 |
| **Python** | **3.11**（3.12 可，3.13 不要） | vLLM 声明 `requires-python >=3.10,<3.15`，classifiers 覆盖 3.10/3.11/3.12；3.11 是生态最稳的一档 | 3.13 上部分科学计算/编译类 wheel 覆盖晚；3.8 已被主流放弃 |
| **CUDA** | **不用选** | pip 装的 torch 自带 CUDA runtime，和驱动解耦；只需 `nvidia-smi` 右上角驱动支持版本 ≥ 12.x | 单独装 CUDA Toolkit 纯属多余，还容易与 torch 内置 runtime 打架 |
| **智能体框架** | **自研轻量 ReAct 循环**（约 200 行）+ `openai` SDK | 论文要"可解释轨迹"，需要逐步记录思考/工具名/参数/观察；自研才能把日志格式完全捏在手里 | **不要 LangChain**：把 prompt、工具调用、重试都埋进抽象层，轨迹难对齐、复现难、审稿人问"你自己做了什么"不好答。需要多智能体时再上 LangGraph |
| **表格解析** | `lxml` + `beautifulsoup4` + `pandas` + `openpyxl` | 轻、快、可控；WTQ 是 HTML、TableEval 是 Excel、HiTab 是 JSON | 不上 Docling / Unstructured：黑盒多、改不动，且本课题核心是"自己控制序列化"，不能被框架代劳 |
| **评测** | 自研脚本（指标自定义：EM / ACC_num / ToolArgAcc / token / 延迟） | 表格 QA 的答案解析规则高度定制，通用框架塞不进去 | 初期不上 lm-eval-harness（可后加做通用对照），不上 OpenCompass（重） |
| **实验管理** | YAML 配置 + JSONL 结果 + 目录快照 | 够用、透明、好复查 | 初期不上 Hydra / W&B；等实验矩阵变复杂再引入 |

---

## 二、装环境（AutoDL）

```bash
# 1) 选实例：RTX 4090 24GB，镜像选任意 PyTorch 2.x（自带驱动即可，镜像里的 torch 不用管）
# 2) 克隆本仓到 /root/autodl-tmp/code，并进入第 1 周目录
cd /root/autodl-tmp/code/week1

# 3) 一键搭建（建 conda 环境 + 装依赖 + 自检）
bash scripts/setup_autodl.sh --with-model
```

手工版：

```bash
nvidia-smi                                   # 看驱动与 CUDA Version
conda create -n tabenv python=3.11 -y
conda activate tabenv
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -e .                             # 安装 tabagent 包
python scripts/check_env.py                  # 自检，必须全绿
```

**断线重连后**（AutoDL 每次登录都要重新激活）：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate tabenv
```

---

## 三、跑通全链路（第 0 号实验）

```bash
python scripts/smoke_test.py --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct
```

它会用一张**含合并单元格与多级表头**的小表，三种格式各问 3 题，输出答案对照表 + prompt token 数。
这一步同时验证：模型能加载、bf16 正常、表格 prompt 格式对、答案解析规则可用。

预期看到什么：

- 三种格式都能答对 3 题 → 链路通，可以放量
- HTML 的 prompt token 明显高于 CSV → 这就是"结构显式度的成本"，是预实验要量化的东西
- 若某格式答错，先记进失败案例库，不要急着换模型

---

## 四、起服务（交互式智能体调试用）

```bash
# 前台
vllm serve /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
    --served-model-name qwen7b \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --enforce-eager \
    --port 8000
```

四个参数的理由：

| 参数 | 理由 |
|---|---|
| `--dtype bfloat16` | **不要量化**。4090 装得下 bf16（权重约 15.2GB），量化会变成"格式 vs 精度"的混淆变量 |
| `--max-model-len 32768` | Qwen2.5 原生 32K；单表最长的 HTML 也就 5–8K，留足余量 |
| `--enforce-eager` | 关 CUDA graph，降低批处理非确定性。你这个实验靠"配对比较"出结论，确定性比速度重要 |
| `--gpu-memory-utilization 0.90` | 留 10% 给激活，避免 OOM |

本地 SSH 隧道访问：`ssh -L 8000:127.0.0.1:8000 -p <端口> root@<AutoDL地址>`

---

## 五、十条必踩的坑（提前避开）

1. **不要手动装 torch**。`pip install vllm` 会带入匹配版本；先装 torch 再装 vllm，十有八九冲突。
2. **不要用 CUDA 11.8 镜像**。4090 是 sm_89，cu118 的 wheel 已停止维护。
3. **不要装 Python 3.13**。生态覆盖不全，出问题时难以判断是代码问题还是环境问题。
4. **`--dtype` 必须显式写 bfloat16**。默认可能走 float16，表格长文本下更容易溢出。
5. **模型放 `/root/autodl-tmp`**，不要放系统盘（系统盘小且换实例会丢）。
6. **先 `source /etc/network_turbo`** 再装包/下模型，否则速度感人。
7. **`pip freeze > requirements.lock.txt`** 进代码仓。AutoDL 换实例环境全丢，这一步能省半天。
8. **结果别只留在实例上**。跑完立刻下载回本地，实例释放后数据不可恢复。
9. **无卡模式（约 0.1 元/时）写代码调 bug**，确认要出数了再开卡。4090 约 2 元/时。
10. **vLLM 的批处理不完全确定**。同题 `temperature=0` 重复跑可能有细微差异，论文里要报"重复一致率"。

---

## 六、代码结构与质量门禁

### 6.1 架构：Grid 是唯一真相源

```
HTML 表格
   │  tabagent.grid.parse_html_table
   ▼
Grid(cells, merged_regions, header_depth)   ← 唯一真相源，含校验
   │  tabagent.serialize.render(fmt, grid)
   ├── csv          fill-forward 展开 + 复合列名
   ├── markdown     同展开规则，仅标记不同
   ├── html         保留原生 rowspan/colspan
   └── html+card    前置结构卡片(JSON) + 原生 HTML
```

**为什么必须这样设计**：四种格式若各写各的解析逻辑，格式对比就退化成
"四份手写字符串的对比"，换一张表立刻失效，审稿人也无法复现。
`Grid` 一次校验（越界 / 重叠 / anchor 一致性），四路渲染共用。

### 6.2 目录

```
week1/
  pyproject.toml            # 包定义（pip install -e . 后可直接 import tabagent）
  requirements.txt          # 业务依赖（torch/vllm 交给 vllm 决定）
  src/tabagent/
    grid.py                 # Grid 模型 + HTML 解析 + L1/L2/L3 分层判定
    serialize.py            # 四种格式 + 结构卡片（全部由 Grid 渲染）
    normalize.py            # 答案解析与判分（EM / 数值容差 / 多值 / parse-fail）
  tests/
    test_grid.py            # 解析、合并、往返、分层、非法输入
    test_contracts.py       # 序列化公平性契约 + 判分契约
  scripts/
    setup_autodl.sh         # 一键搭建（环境/依赖/模型/数据/自检）
    check_env.py            # 环境自检 + 24GB 显存预算估算
    smoke_test.py           # 第 0 号实验；--dry-run 无需 GPU
    validate_parse.py       # 在真实 WTQ 表格上验证解析鲁棒性（纯 CPU）
    build_dataset.py        # 按 L1/L2/L3 分层抽样，生成 bench_v1.jsonl
    run_experiment.py       # 主执行器：格式×层级配对评测；--fake 可无 GPU 自测
  data/  results/  figures/ # 数据、结果、图（data/results 不入库）
```

### 6.3 质量门禁（改代码后必须全绿）

```bash
python -m unittest discover -s tests -t tests      # 31 项契约测试
python scripts/smoke_test.py --dry-run             # 数据链路，无需 GPU
python scripts/validate_parse.py --limit 200       # 真实表格解析验证（需 WTQ 数据）
```

两组测试是**实验有效性的前提**，不是锦上添花：

| 测试组 | 守住什么 |
|---|---|
| `test_no_format_drops_cell_text` | 任何格式都不得丢失单元格文本，否则"格式对比"变成"信息量对比" |
| `test_row_and_column_counts_agree` | CSV / Markdown / HTML 的行列数必须与 Grid 一致 |
| `test_html_roundtrip_is_grid` | HTML 解析 → 渲染 → 再解析，必须回到同一 Grid |
| `test_cost_ordering` | CSV < Markdown < HTML 的字符成本次序（结构显式度的代价） |
| `test_card_fields` | 结构卡片的列数、合并区数、列类型推断正确 |
| 判分契约 | 数值容差、括号负数、多值集合、空答案为 parse-fail 而非答错 |

> 已修的两类真实缺陷：① lxml 的 `HTMLParser` 默认按 latin-1 解码，
> 不显式声明 `encoding="utf-8"` 时中文全变乱码、往返解析失败；
> ② 复合列名用 `|` 做分隔符会破坏 Markdown 表格结构，已改为 `_`。

### 6.5 解析鲁棒性验证（真实数据，最容易被忽略的一步）

合成表测不出真实维基表格的脏结构。`validate_parse.py` 用 WTQ 官方 TSV 当金标准，
逐格比对，把问题分成四类：

| 判定 | 含义 | 该怎么做 |
|---|---|---|
| `ok` | 行列与单元格都对得上 | — |
| `shape_mismatch` | 行列数与 TSV 不一致 | 多半是嵌套 `<table>` 取错或 colspan 越界 |
| `cell_mismatch` | 行列对但文本冲突率 > 2% | 查是否取到说明文字/脚注 |
| `parse_error` | 直接抛异常 | 最高优先级，样例必须进 `tests/` 做回归 |

> 合并单元格的"约定差异"（TSV 只写首行、我们 fill-forward）**不算冲突**：
> 只统计"双方都非空且不相等"的格子。

已知并已修复的真实缺陷：行不齐（某行少几个 `<td>`）原本会让整张表抛
`ValueError`，现改为补空串（见 `tests/test_grid.py::TestRaggedRows`）。

### 6.6 分层抽样（解析验证之后立刻做）

```bash
python scripts/build_dataset.py --dry-run     # 只看每层可用题量
python scripts/build_dataset.py              # 抽 150/层，写 data/processed/bench_v1.jsonl
```

实测可用量（WTQ 2108 表）：L1 = 1499 表 / L2 = 66 表 / L3 = 543 表。
**L2 表数不足**，脚本会告警——多级表头样本需从 HiTab 补（其 98.1% 为层级表）。

抽样用「层内轮转」而非纯随机：第 1 轮每表取 1 题、第 2 轮再取 1 题，
避免被少数挂题多的大表主导。

### 6.7 跑预实验

**依赖版本必须成套**（torch 2.5.1 只能配 vLLM 0.8.x + transformers 4.51.x）：

```bash
pip install "vllm==0.8.5" "transformers==4.51.3" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

transformers 5.x 要求 torch>=2.6，与 torch 2.5.1 冲突（会静默禁用 PyTorch）。
若 vLLM 安装失败，可先跑 `--hf`（transformers 直推，慢约 10 倍）不阻塞实验。

```bash
# 1) 抽样（450 题：150/层）
python scripts/build_dataset.py --n-per-level 150 --max-per-table 3

# 2) 无 GPU 自检全链路（假模型，验证抽象层/判分/统计）
python scripts/run_experiment.py --fake --limit 12

# 3) 真实推理（切有卡模式；默认 32K 上下文）
python scripts/run_experiment.py \
    --formats csv,markdown,html,html+card \
    --max-model-len 32768 --out results/r1

# vLLM 不可用时的兜底（同样产出一样的结果文件）
python scripts/run_experiment.py --hf \
    --formats csv,markdown,html,html+card --out results/r1
```

产出 `results/r1/predictions.jsonl`（逐条，含判分状态）与
`metrics.json`（按格式、按格式×层级、McNemar 配对检验）。

**配对设计**：同一 `item_id` 在每种格式下各跑一次，因此可直接做 McNemar。

### 6.8 长度过滤与配对保护

WTQ 最大表 754 行 × 25 列，HTML/结构卡片序列化后可能超过上下文。
处理原则：

* **题级过滤**：只要任一格式超限，整题从所有格式剔除——否则会出现
  "CSV 有 450 题、html+card 只有 380 题"的不可比情况，配对检验失效；
* **超限率写进结果**：`metrics.json` 的 `length_filter` 记录按层剔除数与
  "因哪个格式超限"，明细落 `dropped_overlength.jsonl`；
* **这是结论不是事故**：大表用 HTML 装不进上下文，本身就是"结构显式度的
  token 成本"维度的实证。

### 6.4 编码约定

- 一切对表格的读写都走 `Grid`，禁止在实验脚本里手工拼表格字符串；
- 判分只用 `tabagent.normalize.check()`，禁止各自实现；
- 序列化器的改动必须先加测试再改实现。

## 七、下一步

按周计划，环境通了之后依次做：

1. `src/parse/` 结构重建（HiTab `merged_regions` → `rowspan/colspan`）
2. `src/serialize/` 四种格式 + 单测（3 张手造表验证 span 展开）
3. 分层抽样 450 题（L1/L2/L3 各 150）+ 自动打标
4. `src/infer/` 批量推理（断点续跑 + 缓存）
5. 跑 R1 主实验（1,800 次）→ 出「结构复杂度 × 格式」热力图
