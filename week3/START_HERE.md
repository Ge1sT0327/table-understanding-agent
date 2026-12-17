# 表格理解毕设 · 第 2 至 4 周实验指导
这次先完成第 3 周。第 4 周程序已备好，等看过第 3 周轨迹后再用。只需把 WTQ_AutoDL_W3_W4.zip 交给下游模型，无需给它账号、密钥或服务器权限。

## 1　谁负责什么

- 下游模型在 CPU 上读代码、跑自检、核对实验设计和命令。把 HANDOFF.md 的内容直接发给它。
- 你在 AutoDL 上启动原先能跑第一周的 GPU 环境，上传原压缩包，执行下列命令。程序直接加载本地模型，单进程顺序推理，不用启动 API 服务，也不用安装此项目或下载 WTQ。
- 分析时给下游模型原包与 w3_r1.zip。先核对 48 条记录齐全，再看错例。遇到报错可发完整错误栈和环境版本，遮掉密钥。

## 2　第 2 周已经完成的部分

用旧预测做复核，没有新 GPU 工作。../week2/ 中的 metrics.csv、pairs.csv 是四种表示的原评分与保守评分对照。numeric_review.csv 是 58 条数值判分复核，cases30.csv 是定向抽取的 30 道对照案例。先看 L2-0015（是否含等于）、L3-0020（是否漏掉脚注星号）和 L1-0014（是否只计正值）。原分与保守分都保留。不要把保守分当官方分。

第一周有 125 题来自官方未见表测试集。接下来的诊断题均来自训练划分。这个小实验用于找问题，不能据此报告正式测试集表现。

## 3　第 3 周上机，只跑这一组

把压缩包上传至 /root/autodl-tmp。下面按你原仓库的目录和环境名编写。建议选单卡 4090、使用第一周已验证的 tabenv 环境、Qwen2.5-7B-Instruct 本地权重、bf16 和 vLLM 0.8.5。若同一张卡还跑着旧服务，先确认显存占用。进入空目录解压，已有同名目录时换一个新目录，避免混用旧文件。

```bash
cd /root/autodl-tmp
source /root/miniconda3/etc/profile.d/conda.sh
conda activate tabenv
mkdir -p pilot_r1
unzip -n WTQ_AutoDL_W3_W4.zip -d pilot_r1
cd pilot_r1/wtq_steps
python run.py check
python test_runner.py
```

看到 PASS 和 8 项测试 OK 后再执行下列命令。若权重目录不同，只改 MODEL 的值。若已有 w3_r1 输出，换用 w3_r2。不要先运行旧实验包的 run_probe.py，两套运行方式独立。

```bash
MODEL=/root/autodl-tmp/models/Qwen2.5-7B-Instruct
nvidia-smi
python -c "import torch,vllm; print(torch.__version__,vllm.__version__,torch.cuda.is_available())"
ls "$MODEL/config.json"
python run.py w3 --model "$MODEL" --out w3_r1
```

完成标志为 48/48 和 DONE。下载当前目录的 w3_r1.zip，保存后可关闭实例节省费用。check 只回放参考动作，不调用模型，不产生正式结果。

### 这 48 条测什么

24 道旧开发题共 23 张表，每个结构层 4 道定位题和 4 道筛选题。每题分别输入 HTML 与 Markdown。两份提示只换表格。每道题事先告诉模型应该定位还是筛选。定位输出行列坐标，筛选输出列、比较符、比较值。程序负责查表或数行。第 3 周没有测试自主工具选择。

- summary.csv 每种格式看 task=all 的一行，每行分母 24。lookup、filter 各 12 题。通过数除以 n 才是比例，answer_pct 已转百分数。不要把 all 和子组重复相加。
- 先看 json_ok 和 exec_ok，判断模型会不会按约定输出。再看 args_ok（规范参数匹配）、evidence_ok（筛选行集或定位坐标相同）、answer_ok（最终答案相同）。重点检查 right_answer_wrong_evidence，表示答案碰巧对但证据不对。等价条件有时参数不同，需要另看行集。
- pairs.csv 给出同题两种格式的净差和单侧成功题号。左边为 HTML，右边为 Markdown。每题占 4.17 个百分点，只作描述。
- trace.jsonl 保留模型原文、工具输入输出、耗时与词元，item_id 对应 data/references.jsonl。config.json 记录版本与配置。原始题目、表格和提示在 data/jobs.jsonl 中。程序只将提示送给模型，不发送参考答案文件。

### 先读一题

L2-0015 问奖金至少 50 万美元的系列赛有几个。按原表第 7 列筛选，条件 ge 500000，命中正文第 1、5、13 行，答案为 3。若写 gt，就会漏掉刚好 50 万的第 13 行。对照模型实际参数后再下判断。

### 遇到问题

- 找不到 config.json 时，检查真实模型路径。无法导入 vllm 时，先确认环境，不要无条件升级 torch 或 transformers。
- 显存不足时先核对卡上其他进程。必要时用 --context 16384 另起输出目录并记录变动，遇到超长不要截断或丢单侧样本。每次运行只加载一次模型。
- 程序因模型或硬件异常退出时会留下已写入的轨迹，请保留目录。没有 DONE 和完整压缩包就不合并为正式结果。模型输出无效 JSON 属于实验失败样本，按原样保留在分母，不逐题重试。

## 4　第 4 周预案，读完第 3 周结果再执行

如果格式错误很多，先核查模板和聊天接口，另起版本复测。若格式正常而证据常错，优先查选列、条件边界、去重和脚注。若两组差距很小，也要保留原结果。第 4 周小样本已提前锁定，不能看完第 3 周结果再挑有利题。

在同一个 wtq_steps 目录执行，权重目录按实际调整。

```bash
python run.py w4 --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct --out w4_r1
```

12 道题 × 两种表示 × 两种方法，共 48 个题级运行。每层固定 2 道定位和 2 道筛选。两种方法都重新跑，统一用 JSON 包装最终答案，按同一个答案函数打分。直接回答组一次输出。智能体组可直接回答，或选择 lookup、filter，观察后再回答。filter 会返回行号和数量。最多 3 次工具尝试，再给 1 次最终回答，重复完全相同的动作则停止。每步再次输入相同格式的原表与已有观察。本原型只覆盖单表定位及筛选计数，尚未覆盖事实验证和完整通用工具集。

优先看 pairs.csv 中同格式下 agent 对 direct 的 left_only 和 right_only，分别是救回与损失的题数，再看调用次数和延迟。每组 12 题，每题占 8.33 个百分点。48 个题级运行可能产生更多模型请求。不要把第 3 周固定工具的成绩当成第 4 周的直接回答基线。

## 复现边界

两周均为单卡、单条顺序请求，温度 0，top_p 1，最多生成 96 词元，随机种子 42，推理前有一次不计分预热。每步耗时为墙钟时间，包含聊天模板及模型调用开销。工具计时单列。上下文超限或服务中断请记录。工具清洗只处理这一小批题的数字、千分位、脚注与特定克数写法。clean 也是本小实验的统一答案匹配口径，不能替代 WTQ 官方评价。正式测试前需冻结评分方案。

原项目 https://github.com/Ge1sT0327/table-understanding-agent
WTQ 数据与表格来自 Pasupat & Liang (2015) https://github.com/ppasupat/WikiTableQuestions 。相应数据及其改编部分采用 CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ 。本包转换了表示、选择了训练子集并增加参考动作，未改动远程仓库。

