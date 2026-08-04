# SDC-OR 实现学习笔记

> **定位**：对照源码理解「每一块怎么做的」。学术动机与契约总览见 [`GUIDE.md`](GUIDE.md)。  
> **代码入口**：`sdc/run.py` · 核心逻辑：`pipeline.py` / `templates.py` / `evolve.py`  
> **最后更新**：2026-08-04

---

## 目录

1. [先建立心智模型](#1-先建立心智模型)
2. [仓库地图与运行入口](#2-仓库地图与运行入口)
3. [数据与切分](#3-数据与切分)
4. [四组消融实验](#4-四组消融实验)
5. [Schema Extractor](#5-schema-extractor)
6. [BM25 检索（自实现）](#6-bm25-检索自实现)
7. [分类](#7-分类)
8. [Data Planner + Verifier](#8-data-planner--verifier)
9. [Modeler + Jinja2 CodeGen](#9-modeler--jinja2-codegen)
10. [bare_codegen 旁路](#10-bare_codegen-旁路)
11. [端到端编排 `run_sdc_pipeline`](#11-端到端编排-run_sdc_pipeline)
12. [自进化：GEPA 风格 Prompt 搜索](#12-自进化gepa-风格-prompt-搜索)
13. [TPE 风格超参搜索（贝叶斯优化近似）](#13-tpe-风格超参搜索贝叶斯优化近似)
14. [评分与报告](#14-评分与报告)
15. [实现边界（读代码时别误解）](#15-实现边界读代码时别误解)

---

## 1. 先建立心智模型

**问题**：自然语言题面 + 若干 CSV → 可执行的 Gurobi Python，目标值对齐 `Label-objective`。

**原文 LEAN-LLM-OPT 的痛点**（改造动机）：

- 用 embedding top-k 从用户 CSV **抽行**当系数 → 子集题容易误召回
- LLM 把数值 **抄进** prompt / 代码字面量 → 截断、抄错
- Few-Shot 示范里夹杂数值数组

**本仓库做法（Schema-Driven Codegen）**：

```
LLM 只产出结构（列绑定、过滤、约束骨架）
数值由 pandas.read_csv 在生成代码运行时读入
```

主链路（SDC）：

```
Query + Dataset_address
  → Schema（列/dtype/行数/head3，无全表数值）
  → [可选] 分类得到 Problem Type
  → Data Planner → data_plan.json
  → Verifier（规则校验；失败带反馈重试）
  → Modeler → model_spec.json
  → Jinja2 模板 → gurobipy 脚本
  → Gurobi 求解 → 相对误差 < 1e-4
```

**数值不进 LLM context**：prompt 里最多有 `head(3)` 样例字符串，系数循环由模板写死为 `df[column].values`。

---

## 2. 仓库地图与运行入口

| 路径 | 职责 |
|------|------|
| `sdc/run.py` | CLI：`split` / `preflight` / `dry-run` / `smoke` / `run` / `evolve` / `score` / `report` |
| `sdc/pipeline.py` | Schema、BM25、分类、Planner、Verifier、Modeler、`run_sdc_pipeline` / `run_bare` |
| `sdc/templates.py` | `DATA_PLAN_SCHEMA` / `MODEL_SPEC_SCHEMA`、各题型 Jinja2、`render_code` |
| `sdc/evolve.py` | Val 上 prompt 变异 + TPE 式搜 RAG 超参 |
| `sdc/config.yaml` | 唯一用户配置（路径、RAG、进化权重、prompts、实验开关） |
| `vendor/leanopt_exp.py` | LLM factory、`RunLogger`、token/cost 记账 |
| `vendor/score_runs.py` | 隔离进程执行生成代码，写 `scored.csv` |
| `Test_Dataset/Large-scale-or/` | 101 题主表 + 各题型 CSV |

常用命令：

```bash
py sdc/run.py split
py sdc/run.py run --experiment sdc_full --split test
py sdc/run.py evolve
py sdc/run.py score && py sdc/run.py report
```

`dry_run=True` 时 `LLMRunner` 不调 API，用启发式 mock（分类关键词、`build_heuristic_plan`、默认 model_spec），用于验证流水线骨架。

---

## 3. 数据与切分

### 3.1 主表

`Test_Dataset/Large-scale-or/Large-scale-or-101.csv`，关键列：

| 列 | 用途 |
|----|------|
| `Problem Type` | 真值题型（NRM/RA/TP/AP/UFLP/Mixture/Others…） |
| `Query` | 自然语言题面 |
| `Dataset_address` | 1~N 个 CSV 路径（换行分隔） |
| `Label-objective` | GT 最优目标值 |
| `Label-model` | GT 数学模型（Train 语料摘要用） |

题型归一：`normalize_problem_type`（`templates.py`）把 UFLP → FLP 模板族，Mixture / Others* → Others。

### 3.2 切分算法（`run.make_splits`）

设计目标：**同数据目录不泄漏到多个 split**，且按题型分层。

```
group_key = f"{Problem Type}::{Dataset_address 首文件父目录}"
→ 每个 group 整体进入 train / val / test 之一
seed=20250101，按题型分别 shuffle 再按 60/20/20 切
```

实现要点：

1. 用 `defaultdict` 把 instance_id 聚到 group
2. 再按 `Problem Type` 把 group 列表分组
3. 每个题型内：`n_train / n_val / n_test`；题数 < 3 时有特殊兜底，避免某一侧空集

产出：`sdc/splits.json`。**Test 禁止**进入 `evolve` 的选择过程。

---

## 4. 四组消融实验

配置在 `config.yaml` → `experiments`，由 `_experiment_flags` 读成四个布尔开关：

| ID | 含义 | 分类 | RAG | 进化 | oracle_type |
|----|------|:----:|:---:|:----:|:-----------:|
| `bare_codegen` | 单次 LLM 直接写完整 Gurobi | ✗ | ✗ | ✗ | ✗ |
| `sdc_oracle` | 用真值 Type 路由，测 SDC 本体 | ✗ | ✓ | ✗ | ✓ |
| `sdc_full` | BM25+LLM 分类 + 完整 SDC | ✓ | ✓ | ✗ | ✗ |
| `sdc_evolved` | 同 sdc_full，加载 Val 进化产物 | ✓ | ✓ | ✓ | ✗ |

科学问题对应关系：

- `bare_codegen`：强模型单次 codegen 上限
- `sdc_oracle`：去掉分类噪声后 SDC 有多好
- `sdc_full`：端到端（含分类误差）
- `sdc_evolved`：prompt / RAG 超参进化有无增益

`sdc_evolved` 启动时 `load_evolved()` 读 `evolution/best_prompts.json`，覆盖 `prompts` 与 `rag_params`。

---

## 5. Schema Extractor

**文件**：`pipeline.extract_schema` / `schema_to_prompt`

对 `Dataset_address` 里每个相对路径：

1. `resolve_repo_path` 拼到仓库根
2. `pd.read_csv(..., nrows=10)`（utf-8 失败则 gbk）
3. 行数：扫文件行数 − 1（比整表 `len(df)` 便宜）
4. `head(3)` 每个单元格转成短字符串（`[:80]`），**不是**全表数值

`schema_to_prompt` 把结果格式化成：

```
File 0: Test_Dataset/.../xxx.csv
  columns: [...]
  dtypes: {...}
  n_rows: 2000
  head(3): [...]
```

这就是送进 Planner / bare LLM 的「表结构视图」。

---

## 6. BM25 检索（自实现）

**文件**：`pipeline.BM25Index`  
**为何自实现**：不依赖第二套 embedding API；语料是 Train 题的 Query/Type/路径摘要，不是用户 CSV 行。

### 6.1 分词

```python
re.findall(r"[a-zA-Z0-9_\u4e00-\u9fff]+", text.lower())
```

英文数字下划线 + 汉字。

### 6.2 建库

```python
idx.add(text, meta)   # 存 token 列表 + meta
idx.build()           # 算 avgdl 与 IDF
```

IDF（Okapi 变体，与常见 Lucene 写法一致）：

\[
\mathrm{IDF}(t)=\log\left(1+\frac{N-\mathrm{df}(t)+0.5}{\mathrm{df}(t)+0.5}\right)
\]

### 6.3 打分

对 query 每个 term，若在文档出现：

\[
\mathrm{score}+=\mathrm{IDF}(t)\cdot\frac{f(t,D)\,(k_1+1)}{f(t,D)+k_1\bigl(1-b+b\cdot|D|/\mathrm{avgdl}\bigr)}
\]

默认 `k1=1.2`，`b=0.75`（可被进化覆盖）。

### 6.4 检索选项

| 参数 | 作用 |
|------|------|
| `top_k` | 返回条数 |
| `type_filter` | Planner 检索时按题型过滤，避免跨模板范例 |
| `exclude_ids` | 排除当前 `instance_id`，防泄漏 |

### 6.5 语料怎么建（`build_corpus_from_rows`）

每条 Train 文档文本 = `Query + Problem Type + Dataset_address[:200] + Label-model[:500]`。  
meta 里挂 **结构范例**：优先 `plan_example_from_row`（对该题真实 schema 跑启发式 plan）；失败则回退 `example_data_plan(type)`（按题型、对齐 Train 典型 CSV 列名的静态 JSON）。

### 6.6 离线指标（`compute_rag_metrics`）

对 Val/Test 查询：

- **Recall@k**：top-k 是否出现同 Type
- **MRR**：首个同 Type 命中排名倒数
- **type_purity**：top-k 中同 Type 比例

写入 `reports/rag_metrics.csv`。

---

## 7. 分类

**函数**：`classify_instance`

仅 `sdc_full` / `sdc_evolved` 走这条路径（`use_classification=True`）。

流程：

1. 若有 BM25：用 Query 搜 Train，拼成  
   `- type=... query=...` 几行上下文
2. System = `prompts.classifier`；User = Query + Retrieved examples
3. LLM 返回多行时只取 **第一行** 当标签
4. `normalize_problem_type` 归一

`sdc_oracle` 则直接：

```python
predicted_type = normalize_problem_type(gold)
```

不调 classifier。

---

## 8. Data Planner + Verifier

### 8.1 Planner（`plan_data`）

输入拼装：

```
Problem type: ...
Query: ...
Schema: <schema_to_prompt>
Structure examples: <BM25 命中的 data_plan_example JSON 列表，或默认 example_data_plan>
```

输出：严格 JSON → `extract_json_block`（先整段 parse，再找 \`\`\`json fence，再找最外层 `{}`）。

循环：`attempt in range(max_retries + 1)`（默认 max_retries=2 → 最多 3 次）：

1. 调 `data_planner` role
2. `verify_data_plan`
3. 失败则把 errors 追加到下一轮 user 的 `Previous errors (fix these)`

全部失败且非 dry-run：返回 `plan_errs`，上游标 `plan_invalid`。  
**不回退 CSVQA**（与原文热路径刻意不同）。

### 8.2 Verifier（`verify_data_plan`）

可单测的规则：

1. 满足 `DATA_PLAN_SCHEMA`（手写 draft-07 子集校验器 `validate_json_schema`）
2. 每个 `bindings.*.column` ∈ 对应 file 的 `columns`
3. 若有 `row_filter`：真读 CSV，`apply_row_filter` 后行数必须 > 0
4. TP 且文件 ≥ 3：`tables` 长度至少 3

`apply_row_filter` 支持：`contains` / `eq` / `ne` / `in`。  
子集题（「只要 Fashion」）靠 `contains`，**不用** embedding 抽行。

### 8.3 dry-run 启发式（`build_heuristic_plan`）

按题型用列名关键词模糊匹配（Revenue/Demand/…），生成可用 plan，保证无 API 时 Verifier 也能过。

---

## 9. Modeler + Jinja2 CodeGen

### 9.1 Modeler（`build_model_spec`）

输入：Query + 已校验 `data_plan`。  
输出：`model_spec`（sense / variables / objective / constraints）。  
JSON Schema 失败或解析失败 → 回退 `default_model_spec(family)`，warnings 记入 `extra`。

Modeler **没有**读 CSV 的 Tool；不能也不该产出 inline 系数数组。

### 9.2 模板渲染（`render_code`）

按归一题型选模板：

| family | 模板要点 |
|--------|----------|
| NRM | 单表；可选 row_filter；`x[i]≤inventory, demand`；MAXIMIZE revenue |
| TP | 三表 demand/supply/cost；连续变量运输量 |
| RA | profit × resource；资源上限约束 |
| AP | 代价矩阵或 agent-task-cost 长表；0-1 指派 |
| FLP/UFLP | 开设施二进制 y + 流量 x；fixed + transport |
| Others | 通用兜底模板 |

上下文注入：`repo_root`、`paths`、`bindings`、`row_filter`、以及 TP/FLP 的 role→file_index。

生成脚本统一：

- `pd.read_csv(_p(rel))` 读真实文件
- `m.optimize()` 后 `print(f"Optimal objective: {m.ObjVal}")`（供 scorer 正则抓）

**关键点**：列名来自 `data_plan.bindings`，不是 LLM 手写字符串散落在代码各处。

---

## 10. bare_codegen 旁路

**函数**：`run_bare`

单次 LLM（role=`bare`）：

```
System: prompts.bare_codegen
User: Query + CSV Schema
→ extract_python_block → 完整脚本
```

不经 Planner / Verifier / 模板。用于对照「让模型自己写代码」的上限。  
`cmd_run` 里对 `bare_codegen` 走这条分支，其它实验走 `run_sdc_pipeline`。

---

## 11. 端到端编排 `run_sdc_pipeline`

伪代码级顺序：

```
schema = extract_schema(dataset)
if oracle_type: pred = gold
elif use_classification: pred = classify(...)
else: pred = gold   # 防御性默认

plan, errs = plan_data(...); if fail → status=plan_invalid; return
verify again; if fail → plan_invalid
spec = build_model_spec(...)
code = render_code(pred, schema, plan, spec, repo_root)
status = ok | codegen_failed
```

`InstanceResult` 记录：预测类型、plan、spec、code、各 stage 耗时、每次 LLM 的 `CallRecord`（token/cost/latency）。

`run.py` 再经 `write_instance_jsonl` 桥接到 `leanopt_exp.RunLogger`，落盘 `runs/<run_id>/instances.jsonl` + `calls.jsonl`。

---

## 12. 自进化：GEPA 风格 Prompt 搜索

**文件**：`evolve.py` · 命令：`py sdc/run.py evolve`（**仅 Val**）

本仓库实现的是 **GEPA 思想的轻量版**（reflect+mutate 种群搜索），不是完整 DSPy GEPA 库。

### 12.1 个体

```python
PromptIndividual(
  version, prompts={classifier, data_planner, modeler, ...},
  rag_params={top_k, bm25_k1, bm25_b, planner_retries},
  fitness, per_instance_scores, cost_usd
)
```

### 12.2 变异（`mutate_prompt`）

按 module 从固定 hint 池抽一条，**追加**到原 instruction 末尾（例如「Always include row_filter when…」）。  
不是 LLM reflect；是确定性字符串拼接 + 随机选 hint。

### 12.3 父代选择：coverage-Pareto（`coverage_pareto_select`）

- 个体带 `per_instance_scores`（每题一个标量）
- 支配：对所有题 ≥，且至少一题 > → A 支配 B
- 取非支配前沿，再随机抽一个父代  
→ 保留「某题型 niche 很强」的个体，避免只盯 aggregate。

### 12.4 主循环（`run_evolution`）

```
1. baseline = 配置里的 prompts + 默认 RAG，在 Val minibatch 上评估
2. for child_i in 0..max_children-1 (默认 12):
     parent = coverage_pareto_select(population)
     module = modules[round_robin]   # classifier → planner → modeler → …
     child.prompts[module] = mutate(parent...)
     child.rag_params = tpe_sample(...) 或继承 parent
     evaluate on minibatch; append population
3. 取 fitness 前 3，在完整 Val 上复测
4. 以 winner 为中心再跑 max_optuna_trials 次 TPE 式搜参（默认 30）
5. 写 evolution/evolution_state.json + best_prompts.json
```

### 12.5 Fitness

配置权重（默认）：

\[
0.70\cdot \overline{\mathrm{obj}}
+ 0.15\cdot \overline{\mathrm{cls}}
+ 0.10\cdot \overline{\mathrm{plan\_ok}}
+ 0.05\cdot \mathrm{cost\_term}
\]

**当前实现注意**：进化阶段 **没有真正调 Gurobi**。`evaluate_individual` 里：

```python
obj_score = 0.5 if res.status == "ok" else 0.0  # placeholder
```

即用「codegen 成功」的半权代理目标准确率。正式 Test 准确率仍以 `score_runs` 为准。读论文式表述时要分清这两层。

---

## 13. TPE 风格超参搜索（贝叶斯优化近似）

**文件**：`evolve.tpe_sample`  
**搜索空间**：`top_k∈[1,5]`，`bm25_k1∈[0.8,2.0]`，`bm25_b∈[0,1]`，`planner_retries∈[1,3]`。

### 13.1 标准 TPE（Optuna 里的理论）在做什么

Tree-structured Parzen Estimator：

1. 历史 trial 按目标分成好组 \(G\) / 差组 \(B\)（常取 top 分位数）
2. 用 Parzen 窗估密度 \(l(x)=p(x\mid G)\)，\(g(x)=p(x\mid B)\)
3. 采新点：\(\arg\max_x\, l(x)/g(x)\)（EI 的等价形式之一）
4. 树结构处理条件超参（本项目空间扁平，无树）

这是 **贝叶斯优化** 家族：用历史观测建代理模型，再选下一次试探点，而不是网格穷举。

### 13.2 本仓库实际实现（无 Optuna 依赖）

```python
def tpe_sample(trials, rng, n_candidates=8):
    if len(trials) < 4:
        return 均匀随机采样超参
    ranked = sorted(trials, key=fitness, reverse=True)
    top = ranked[: max(1, len(ranked)//4)]   # 近似「好组」top 25%
    ref = rng.choice(top)                     # 从好组抽一个
    return 在 ref 邻域做小扰动（±1 / ±0.2 等，再 clip）
```

对照标准 TPE：

| 标准 TPE | 本仓库 |
|----------|--------|
| 显式拟合 \(l,g\) 密度 | 不拟合；用 top-25% 经验分布代替「好组」 |
| 最大化 \(l/g\) 选点 | 从好组采样 + 局部扰动（exploration） |
| Optuna study | 手写列表 `tpe_trials` + `evaluate_individual` |

所以文档里说「TPE」时，应理解为：**TPE 思想的邻域采样近似**，不是完整 Parzen 密度比。trial 少（<4）时直接随机，相当于冷启动。

进化主循环里：child 阶段已可能调用 `tpe_sample`；完整 Val 选出 winner 后，再固定 prompts、专门扫 RAG 超参 30 次，更好的替换 winner。

---

## 14. 评分与报告

### 14.1 `vendor/score_runs.py`

对每个 run 的 `instances.jsonl`：

1. 取出生成代码，清理 markdown fence
2. **子进程**执行（墙钟超时），避免死循环拖垮 scorer
3. 工作目录尽量落到该题数据目录（兼容 bare 写相对文件名 `read_csv('xxx.csv')`）
4. 从 stdout 解析 `Optimal objective: ...`
5. `parse_gold(Label-objective)`：处理千分位、货币符、偶发整段 Gurobi 日志
6. 相对误差：

\[
\frac{|\hat{y}-y|}{\max(1,|y|)} < \texttt{tol}\quad(\text{默认 }10^{-4})
\]

写出 `runs/<run_id>/scored.csv`（含 `correct_optimal`）。

### 14.2 `run.py report`

聚合各实验 `scored.csv` → `reports/final_overview.csv`、按题型准确率、RAG 指标、可复现元数据（config sha256 等）。

---

## 15. 实现边界（读代码时别误解）

| 文档常见说法 | 代码真实情况 |
|--------------|--------------|
| GEPA Reflect+Mutate | Mutate = 追加固定 hint；无独立 Reflect LLM |
| Optuna TPE | 无 Optuna；top-25% 邻域扰动近似 |
| 进化 fitness 含 objective_accuracy | 进化期内 obj 用 0.5 placeholder，未调 Gurobi |
| Agentic RAG / Dense+RRF+Rerank | 实际只有 **BM25** |
| CSVQA fallback | **已删除**；Verifier 失败 = `plan_invalid` |
| ReAct + FileQA 分类 | 实际是 BM25 拼上下文 + 单次 LLM |

这些简化是刻意的：少依赖、可离线 dry-run、实验开关清晰。若要加强，优先方向通常是：

1. 进化评估接入真实 `score_runs`（贵但更真）
2. mutate 改成「失败 feedback → LLM rewrite instruction」
3. TPE 换成真正的 Optuna `TPESampler`

---

## 附录 · 读源码顺序建议

1. `config.yaml` 实验开关与 prompts  
2. `pipeline.run_sdc_pipeline` 串起来  
3. `BM25Index.search` + `plan_data` 重试环  
4. `templates.render_code` 选一个题型（建议 NRM）对照生成物  
5. `evolve.run_evolution` + `tpe_sample`  
6. `vendor/score_runs.py` 的相对误差与子进程隔离  

CLI 一条线：`split → dry-run → run → score → report`；进化另线：`evolve → run --experiment sdc_evolved`。
