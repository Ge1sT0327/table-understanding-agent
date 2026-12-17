# 阶段 A 自检报告（第 3 周 WTQ 实验包）

> 课题：《基于 LLMs 的表格理解智能体设计与评测关键技术研究》
> 范围：只做 HANDOFF.md 阶段 A；未运行第 4 周；未产生任何模型成绩；原 zip 包未改动（仓库副本仅调整上述一处文档路径）。
> 包位置：`week3/`（由 `WTQ_AutoDL_W3_W4.zip` 解压后原样入仓；仅 START_HERE.md 一处 week2 相对路径随目录布局调整）

## 0　结论

**包可直接用，无需修改。** 自检与单测全部通过，数据自洽，模型输入无答案泄露，与第 1 周 AutoDL 环境（Python 3.10 / torch 2.6.0+cu124 / vLLM 0.8.5 / transformers 4.51.3 / Qwen2.5-7B-Instruct）兼容。

| 检查项 | 结果 |
|---|---|
| `python run.py check` | `PASS \| W3: 48 and W4: 48 reference replays. NO MODEL RESULTS.`（退出码 0） |
| `python test_runner.py` | `Ran 8 tests ... OK`（退出码 0） |
| 数据完整性 | 24 题 / 23 表 / 48 条 / 三层各 8 / 每层 4 定位 + 4 筛选，全部符合 |
| 参考动作独立复算 | 24/24 一致（rows、gold、answer） |
| 答案泄露 | 未发现 |
| 环境兼容 | 无不兼容项（vLLM 0.8.5 API 逐项对照源码确认） |
| 阻断性缺陷 | 无 |

**执行环境说明（如实区分）**：本机为 Windows + Python 3.13.9 + CPU，无 GPU、无 vLLM。`run.py check` 与 `test_runner.py` 都不导入 torch/vllm（`from vllm import ...` 只在 `get_model` 内部），因此结论可迁移到 AutoDL；Python 3.10 兼容性另用 `ast.parse(feature_version=(3,10))` 复核。

---

## 1　已执行命令与实测输出

```text
# 解压（13 个文件）
wtq_steps/{run.py, tools_table.py, test_runner.py, manifest.json,
           START_HERE.md, HANDOFF.md,
           data/{grids.json, jobs.jsonl, references.jsonl},
           week2/{metrics.csv, pairs.csv, numeric_review.csv, cases30.csv}}

> python run.py check
PASS | W3: 48 and W4: 48 reference replays. NO MODEL RESULTS.     [exit 0]

> python test_runner.py
Ran 8 tests in 0.021s
OK                                                                [exit 0]
```

`check` 只回放参考动作（stub），不调用模型，不产生正式成绩，与 START_HERE 描述一致。

---

## 2　数据完整性核对

| 项 | 要求 | 实测 | 结论 |
|---|---|---|---|
| 题目数 | 24 | 24 个唯一 `item_id`、24 个唯一 `qid` | ✓ |
| 表数 | 23 | 23；`L2-0017` 与 `L2-0083` 共用 `csv/202-csv/265.csv` | ✓ |
| 格式条数 | 两种格式各 24 | html 24 + markdown 24 = 48，且每个 `item_id` 恰好两格式 | ✓ |
| 层级分布 | 三层各 8 | L1 8 / L2 8 / L3 8 | ✓ |
| 每层工具 | 4 定位 + 4 筛选 | 三层均为 lookup 4 + filter 4 | ✓ |
| 工具合计 | 12 / 12 | lookup 12、filter 12 | ✓ |
| 数据划分 | training | 24/24 全部 `training` | ✓ |
| 网格 | 规整、可索引 | 24 张全部矩形；无 `\|`、无换行；空单元格 135/3689 | ✓ |
| 参考答案复算 | 与 `execute()` 一致 | 24/24 的 rows / gold / answer 独立复算一致 | ✓ |
| manifest 校验 | 5 个文件 sha256 | 5/5 通过 | ✓ |
| 换行与编码 | 保证 Linux 解压后哈希不变 | 全部 LF、无 BOM、无 CRLF（run.py 204 行 LF/0 CRLF） | ✓ |

注：`manifest.json` 覆盖 `run.py`、`tools_table.py`、`data/grids.json`、`data/jobs.jsonl`、`data/references.jsonl` 五个文件；`test_runner.py`、`manifest.json` 自身、`week2/*` 未纳入哈希。不影响本次运行，仅记录。

---

## 3　模型输入是否含答案泄露（重点）

**输入构成**（48 条之一）：`指令（按工具类型二选一） + "Table:" + 表格 + "Question: " + 问题`。

| 检查 | 方法 | 结果 |
|---|---|---|
| 同题两格式只换表格 | 切分 `Table:` 与 `Question:` 比对前后缀 | 24/24 前缀一致、问题一致，仅表格段不同 |
| 提示中是否含参考动作/答案字段 | 检索 `gold`/`reference`/`expected`/`answer is` 等 | 无（仅 2 处 `gold`、2 处 `reference` 命中，均为表内列名 Gold / References 与 URL 文本） |
| 指令内是否出现坐标、题号、答案 | 检索 `row N`/`column N`/`L1-`…/答案字符串 | 无 |
| 问题文本是否直含答案 | 逐题匹配 | 无 |
| 表格外是否拼接参考答案 | 比对 `references.jsonl` 与提示生成路径 | 未拼接；`predict(prompt)` 只接收 `prompt`；`refs/grids` 只用于判分 |
| 两种格式信息是否等价 | HTML 解析结果 vs `grids.json`；MD 表头 vs 复合列名；MD 正文 vs HTML 正文 | 24/24 全部一致 |

**关于"工具类型"**：提示会让模型知道该题是 lookup 还是 filter（两套固定指令模板，各 24 条），但不给出行/列坐标或目标值。这是 START_HERE 明示的设计（"每道题事先告诉模型应该定位还是筛选"），不是答案泄露；也意味着第 3 周不测"自主工具选择"。

---

## 4　三题重点核对（参数与参考行）

### L2-0015　`how many series awarded at least $500,000 in prize money?`
- 工具：`filter`；参数：`{"column": 7, "op": "ge", "value": 500000}`（第 7 列 `Prize money USD`）
- 参考行：`[1, 5, 13]` → **answer 3**
- 该列 13 个值：`1,000,000 / 400,000 / 400,000 / 200,000 / 700,000 / 200,000 / 250,000 / 200,000 / 400,000 / 200,000 / 350,000 / 250,000 / 500,000`
- 关键：第 13 行正好 **500,000**，所以必须 `ge`；若写 `gt` 只命中 `[1,5]` → 2（`test_runner.test_boundary` 即锁此行为）

### L3-0020　`how many times was 1st position achieved?`
- 工具：`filter`；参数：`{"column": 10, "op": "eq", "value": "1st"}`（第 10 列 `Position`）
- 参考行：`[2, 11, 21]` → **answer 3**
- 第 21 行原值 `1st*`；`clean()` 会 `rstrip('*')`，故 `1st*` → `1st` 也计入 → 3（若不去星号会得 2）

### L1-0014　`how many airbases have helipads?`
- 工具：`filter`；参数：`{"column": 6, "op": "gt", "value": 0}`（第 6 列 `Helipads`）
- 参考行：`[7, 10, 12, 13, 14, 15, 16, 20]` → **answer 8**
- 该列 21 行含 2 个空值：`0,0,0,空,0,0,10,空,0,20,0,26,35,12,8,20,0,0,0,48,0`
- 关键：`gt 0`（跳过空值、只计正值）= 8；若 `ge 0` 会把 0 计入 = 19

三题的 `args/rows/gold/answer` 均经独立复算一致；`numeric_review.csv` / `cases30.csv` 中对应的判分疑点也与此吻合。

---

## 5　与第 1 周 AutoDL 环境的兼容性

| 项 | 第 1 周已跑通 | 第 3 周包要求 | 结论 |
|---|---|---|---|
| Python | 3.10（tabenv） | 3.10+ | ✓ 三个 `.py` 的 `ast` 3.10 语法复核通过 |
| torch | 2.6.0+cu124 | 仅 `metadata.version` 记录 | ✓ |
| vLLM | 0.8.5 | `LLM` / `chat` / `RequestOutput` | ✓ 逐项对源码确认（见下） |
| transformers | 4.51.3 | 仅记录版本 | ✓ |
| 模型 | Qwen2.5-7B-Instruct（本地权重） | 需 `<model>/config.json` 存在 | ✓ 同路径 `/root/autodl-tmp/models/Qwen2.5-7B-Instruct` |
| 上下文 | 32768 | `--context 32768` | ✓ 最长 prompt 21119 字符（L1-0036 html），估算约 5–6k token，远低于上限 |
| 显存 | 4090 24GB，第 1 周用 0.85 | `gpu_memory_utilization=0.90` | ✓ 可用；略高于第 1 周，运行前先看 `nvidia-smi` 是否有旧服务占卡 |
| 推理方式 | vLLM 离线 `llm.chat` | 单进程顺序、`chat` | ✓ 与本包一致；无需启动 API 服务 |

vLLM 0.8.5 API 核对（拉取 v0.8.5 源码逐项确认）：

| 代码用法 | 0.8.5 是否存在 | 依据 |
|---|---|---|
| `LLM(model=, dtype=, max_model_len=, gpu_memory_utilization=, enforce_eager=, seed=)` | ✓ | `LLM.__init__` 含 `seed` / `gpu_memory_utilization` / `enforce_eager` |
| `LLM.chat(messages, sampling_params=, use_tqdm=)`，`messages` 为 `list[list[msg]]` | ✓ | `chat` 签名与 `use_tqdm` 参数 |
| `SamplingParams(temperature=, top_p=, max_tokens=)` | ✓ | 标准字段 |
| `RequestOutput.prompt_token_ids` | ✓ | v1 `output_processor` 构造时填入 `prompt_token_ids=self.prompt_token_ids` |
| `CompletionOutput.text / token_ids / finish_reason` | ✓ | `outputs.py` 字段定义 |

`trust_remote_code` 未传：Qwen2.5 在 vLLM 0.8.5 为原生支持模型，无影响。

**未发现兼容性问题 → 不需要改任何代码。**

---

## 6　实验设计核对（只核对，不改）

- 第 3 周 = **固定工具类型的单步参数抽取**：24 题 × 2 格式 = 48 次，每次 1 次模型调用；模型只输出 `{"row","column"}`（lookup）或 `{"column","op","value"}`（filter），由程序执行查表/计数并判分。
- 判分链：`json_ok`（严格 JSON 对象）→ `exec_ok`（工具能执行）→ `args_ok`（规范参数匹配）→ `evidence_ok`（行集或坐标一致）→ `answer_ok`（最终答案一致）；另单列 `right_answer_wrong_evidence`。
- 分母固定：`task=all` 为 24，`lookup`/`filter` 各 12；无效输出保留在分母，不重试（符合 START_HERE 口径）。
- 样本量：每题占 4.17 个百分点，配对表只作描述性比较（`pairs.csv` 无显著性检验，与说明一致）。
- 数据来源：全部 training split、23 张表，用于找问题，不能当正式测试集成绩；不要与第 1 周 450 题旧评分直接相减。
- 等价条件：filter 用不同 `op`/`value` 可能得到同一行集（`args_ok=0` 而 `evidence_ok=1`），属预期现象，需结合 `evidence_ok` 看。
- 长度：最长 21119 字符；不会触发上下文截断，无需改 `--context`。

---

## 7　发现的问题与最小修复方案

**阻断性问题：无。** 包内文件一个未改（manifest 5/5 仍为原值）。以下 3 条是"非缺陷、但会影响结果解读"的观察，均**不要求现在改**：

1. **模型可能把 JSON 包进 ```json 代码围栏** → 记 `bad_json`。提示已写 "Output JSON only"；按约定不做后处理、不重试。若 `bad_json` 占比很高，按 START_HERE 走"核查模板/聊天接口、另起版本复测"的分支。
2. **filter 的 `value` 是严格数值/字符串**：`"500,000"` 可以（`clean` 去逗号），但 `"$500,000"` 无法转 `Decimal` → 记 `bad_arguments`。这是评分口径边界，阶段 A 不改；若实测集中出现，再作为发现报告。
3. **manifest 覆盖范围**：只保 5 个文件，`test_runner.py`/`manifest.json`/`week2/*` 未哈希。不影响本次运行。

另：`run.py` 的 `check` 会连第 4 周 48 条参考回放一起自检（只回放，不调用模型），属正常。

---

## 8　第 3 周 AutoDL 完整命令

前提：Zip 已上传到 `/root/autodl-tmp/WTQ_AutoDL_W3_W4.zip`；使用第 1 周跑通的 `tabenv`、`/root/autodl-tmp/models/Qwen2.5-7B-Instruct`、单卡 4090。

```bash
# 1) 进入环境并确认版本/GPU
cd /root/autodl-tmp
source /root/miniconda3/etc/profile.d/conda.sh
conda activate tabenv
python -V
python -c "import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.is_available())"
nvidia-smi                      # 确认显存空闲（若有旧 vLLM 服务先停掉）

# 2) 解压到新目录（避免与旧文件混用）
mkdir -p pilot_r1
unzip -n WTQ_AutoDL_W3_W4.zip -d pilot_r1
cd pilot_r1/wtq_steps

# 3) CPU 自检（不调用模型，不产生成绩）
python run.py check             # 期望：PASS | W3: 48 and W4: 48 reference replays. NO MODEL RESULTS.
python test_runner.py           # 期望：Ran 8 tests ... OK

# 4) 确认模型权重
MODEL=/root/autodl-tmp/models/Qwen2.5-7B-Instruct
ls "$MODEL/config.json"

# 5) 正式运行第 3 周（48 条，单进程顺序）
python run.py w3 --model "$MODEL" --out w3_r1

# 6) 检查产物并下载
ls -l w3_r1 w3_r1.zip
```

预期：模型加载约 25 秒（eager 模式），48 次顺序推理，整轮约 2–5 分钟（估计，以实际为准）；结束时打印 `DONE .../w3_r1.zip`。

异常处理（不改代码）：

| 情况 | 处理 |
|---|---|
| 无 `unzip` 命令 | `python -m zipfile -e WTQ_AutoDL_W3_W4.zip pilot_r1` |
| 目录/zip 已存在 | 换输出名：`--out w3_r2` |
| 显存不足 | 先 `nvidia-smi` 清旧进程；仍不足再 `--context 16384 --out w3_r2` 并在记录中注明 |
| 中途异常退出 | 保留 `w3_r1/`（`trace.jsonl` 逐条 flush），重跑用新目录 `w3_r2`；没有 DONE 与 zip 就不算完整结果 |
| 找不到 `config.json` | 核对真实模型目录，只改 `MODEL` 路径 |

**只跑 `w3`；不要运行 `python run.py w4`。**

---

## 9　下一步（等待）

拿到你上传的 `w3_r1.zip` 后，按 HANDOFF 阶段 B 执行：核验 `config.json`（stage=w3、mode=model、48 条唯一题-格式配对）、用 `data/grids.json` 与参考动作离线抽查计分、按实际分母报告五种指标、列出单侧成功/两侧失败/答案碰巧正确的题号，并给出一页结论、3 个案例、周记草稿与第 4 周建议。
