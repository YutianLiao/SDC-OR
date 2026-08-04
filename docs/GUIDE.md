# SDC-OR 项目指南

> **读者定位**：已读完 [QUICKSTART.md](../QUICKSTART.md)、希望理解架构、实验设计与实现细节的开发者与研究者。  
> **基座论文**：[LEAN-LLM-OPT](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027)  
> **代码入口**：仓库根目录 → `sdc/run.py`  
> **实现学习**：[`LEARNING.md`](LEARNING.md)

---

## 目录

1. [引言与动机](#1-引言与动机)
2. [核心概念](#2-核心概念)
3. [系统架构](#3-系统架构)
4. [Benchmark 与数据治理](#4-benchmark-与数据治理)
5. [四组实验设计](#5-四组实验设计)
6. [SDC 流水线详解](#6-sdc-流水线详解)
7. [JSON 数据契约](#7-json-数据契约)
8. [RAG 与自进化](#8-rag-与自进化)
9. [评测与报告](#9-评测与报告)
10. [与原文基线对比](#10-与原文基线对比)
11. [术语表与 FAQ](#11-术语表与-faq)
12. [变更日志](#12-变更日志)

---

## 1. 引言与动机

### 1.1 问题

大规模运筹优化（OR）建模传统上依赖专家：读题 → 理解 CSV → 写 Gurobi/Pyomo 代码。LLM 可直接生成代码，但在 **101 题级 benchmark** 上常因：

- 把整张 CSV **数值抄进 prompt**（截断、漏行、错系数）
- 用 embedding **top-k 取行** 做子集过滤（2000 行取 900 行时误召回）
- 分类错误导致 **错模板族**

而失败。

### 1.2 SDC-OR 的做法

**Schema-Driven Codegen (SDC)**：LLM 只输出 **结构**（列绑定、过滤条件、约束模板），数值由确定性代码 `read_csv` + Jinja2 模板注入。

一句话链路：

```
Query + CSV → [分类] → Schema → DataPlan → Verifier → ModelSpec → Template → Gurobi → 评分
```

### 1.3 本仓库交付什么

| 交付物 | 路径 |
|--------|------|
| 可运行 CLI | `sdc/run.py` |
| 四组消融实验 | `sdc/config.yaml` → `experiments` |
| 101 题 benchmark | `Test_Dataset/Large-scale-or/` |
| 切分与报告 | `sdc/splits.json`、`reports/` |

---

## 2. 核心概念

| 概念 | 含义 |
|------|------|
| **Schema** | 每题 CSV 的 path / columns / dtypes / n_rows / head(3)，**不含全表数值** |
| **Data Plan** | LLM 输出的 JSON：表角色、列绑定 `bindings`、`row_filter` |
| **Model Spec** | LLM 输出的 JSON：目标方向、变量域、约束结构（无系数） |
| **Template CodeGen** | Jinja2 按题型渲染 `read_csv` + `quicksum` 的 Gurobi 脚本 |
| **Oracle Type** | sdc_oracle：直接用 benchmark 已标注的 `Problem Type` 路由，不跑分类 |
| **plan_invalid** | Verifier 两轮仍失败；**不回退 CSVQA**，计入失败率 |

---

## 3. 系统架构

### 3.1 模块分工

| 模块 | LLM? | 输出 |
|------|:----:|------|
| 分类 (sdc_full / sdc_evolved) | ✓ | Problem Type |
| Schema Extractor | ✗ | `schema.json` |
| Data Planner | ✓ | `data_plan.json` |
| Plan Verifier | ✗ | pass / retry |
| Modeler | ✓ | `model_spec.json` |
| Template CodeGen | ✗ | `.py` gurobipy 脚本 |
| Scorer | ✗ | ObjVal vs GT |

### 3.2 代码地图

```
sdc/
  run.py         # CLI：split / run / evolve / score / report
  pipeline.py    # Schema、BM25、Planner、Verifier、Modeler
  templates.py   # JSON Schema + Jinja2 题型模板
  evolve.py      # Val-only GEPA + TPE
  config.yaml    # 唯一用户配置
vendor/
  leanopt_exp.py # 日志与计账（见 NOTICE）
  score_runs.py  # 隔离 Gurobi 评分
```

### 3.3 Workflow 图

```
Query + Dataset_address
    │
    ▼
[可选] 分类 ──→ Problem Type
    │
    ▼
Schema Extractor (纯 Python)
    │
    ▼
Data Planner (LLM + BM25 结构范例)
    │
    ▼
Verifier ──fail──→ Planner 重试 (≤2)
    │ pass
    ▼
Modeler (LLM)
    │
    ▼
Jinja2 Template → gurobipy 代码
    │
    ▼
Gurobi 求解 → |ObjVal − GT| / |GT| < 1e−4
```

---

## 4. Benchmark 与数据治理

### 4.1 主表结构

文件：`Test_Dataset/Large-scale-or/Large-scale-or-101.csv`（101 行）

| 列 | 含义 |
|----|------|
| `Problem Type` | 题型真值（已标注，无需人工补 type） |
| `Query` | 自然语言题面 |
| `Dataset_address` | 1~N 个 CSV 路径，换行分隔 |
| `Label-objective` | GT 最优目标值 |
| `Label-model` | GT 数学模型 |

### 4.2 题型分布（101 题）

| Type | 约题数 | 说明 |
|------|--------|------|
| NRM | 25 | 单表，Revenue/Demand/Inventory |
| RA | 22 | 通常 products + capacity 两表 |
| UFLP | 14 | 三表；主表标签 UFLP，**路由到 FLP 模板** |
| TP | 9 | demand + supply + cost 三表 |
| AP | 5 | 分配/成本矩阵 |
| Others | 8 | 排班、背包、TSP 等非标 |

> **注意**：101 条逻辑 instance / ~83 套物理 CSV——同一数据目录可对应多条不同 Query；`instance_id` 必须用 DataFrame **原始 index**。

### 4.3 Train / Val / Test 切分

```
seed = 20250101
分层依据 = Problem Type
分组键 = Dataset_address 首文件父目录（同目录不跨集合）
比例 = 60% / 20% / 20%
```

| 集合 | 用途 |
|------|------|
| Train | BM25 语料（结构范例，无数值数组） |
| Val | GEPA prompt 进化、TPE 搜参 |
| Test | 四组实验最终评估（**禁止**参与进化选择） |

生成：`py sdc/run.py split` → `sdc/splits.json`

---

## 5. 四组实验设计

同一 Test 集、同一 tolerance (`1e-4`)、同一 DeepSeek profile。

| ID | 分类 | RAG | 自进化 | 科学问题 |
|----|:----:|:---:|:------:|----------|
| **bare_codegen** | ✗ | ✗ | ✗ | 强模型单次调用上限？ |
| **sdc_oracle** | ✗ | ✓ | ✗ | 去掉分类噪声，SDC 本体多好？ |
| **sdc_full** | ✓ | ✓ | ✗ | 完整 pipeline 端到端效果？ |
| **sdc_evolved** | ✓ | ✓ | ✓ | Val 上进化 prompts/RAG 增益？ |

sdc_oracle 使用 benchmark 已有 `Problem Type` 作 **oracle 路由**，不是新的人工标注。

---

## 6. SDC 流水线详解

### 6.1 Schema Extractor

对每个 `Dataset_address` 中的 CSV：

- 读取 columns、dtypes、n_rows、head(3)
- **数值行不进 LLM prompt**

### 6.2 Data Planner

输入：`Query + schema + Type + BM25 结构范例`  
输出：严格 JSON（见 §7），JSON Schema 校验，失败最多重试 2 轮。

**子集题**（如「只选 Fashion 产品」）：使用 `row_filter: {column, op: contains, value}`，pandas 精确过滤，**不用 embedding top-k**。

### 6.3 Plan Verifier（可单测）

1. `bindings.*.column` 必须存在于 schema
2. TP / UFLP：三表 roles 齐全
3. `row_filter` 应用后行数 > 0
4. 失败 → 反馈给 Planner；仍失败 → `plan_invalid`

### 6.4 Modeler & CodeGen

Modeler 只写结构；Template 按题型（NRM/TP/RA/AP/FLP/Others）渲染 Gurobi 代码。

| 对比 | 原文 LEAN-LLM-OPT | SDC-OR |
|------|-------------------|--------|
| 取数 | CSVQA + FAISS 行 | read_csv + bindings |
| 代码 | get_code 字面量 | Jinja2 模板 |
| 失败 | 隐式 retry | plan_invalid 可解释 |

---

## 7. JSON 数据契约

### 7.1 data_plan.json

```json
{
  "problem_type": "NRM",
  "tables": [{"file_index": 0, "role": "products"}],
  "bindings": {
    "obj_coeff":    {"file_index": 0, "column": "Revenue"},
    "demand_ub":    {"file_index": 0, "column": "Demand"},
    "inventory_ub": {"file_index": 0, "column": "Initial Inventory"}
  },
  "row_filter": {
    "file_index": 0, "column": "Category",
    "op": "contains", "value": "Baby"
  }
}
```

**按题型的典型 bindings：**

| 题型 | bindings |
|------|----------|
| NRM | obj_coeff, demand_ub, inventory_ub |
| TP | demand, supply, cost（三 file_index） |
| RA | profit, resource_use, resource_limit |
| AP | agent, task, cost |
| FLP/UFLP | demand_id, demand, facility_id, fixed_cost + 运输矩阵 |
| Others | 依题而定 |

### 7.2 model_spec.json

```json
{
  "sense": "maximize",
  "variables": [{"name": "x", "vtype": "INTEGER", "lb": 0}],
  "objective": {"expr": "sum(obj_coeff[i] * x[i])"},
  "constraints": [
    {"expr": "x[i] <= inventory_ub[i]", "forall": "i"},
    {"expr": "x[i] <= demand_ub[i]", "forall": "i"}
  ]
}
```

实现与校验逻辑：`sdc/templates.py`

---

## 8. RAG 与自进化

### 8.1 BM25 RAG（默认，无 embedding key）

- **语料**：Train 集的 Query + Type + Label-model 摘要 → 结构范例
- **检索**：按 Type 过滤 + BM25 top-k（默认 k=2）
- **防泄漏**：exclude 当前 instance_id；Test 不进 Train 语料

Okapi BM25 评分；TPE 在 Val 上搜索 k、k1、b、planner_retries。

**离线指标**（`reports/rag_metrics.csv`）：Recall@k、MRR、type_purity

### 8.2 GEPA 风格 Prompt 进化（仅 Val）

- **individual**：`{classifier, data_planner, modeler}` prompts + RAG 超参
- 最多 12 child；coverage-Pareto 选父代；round-robin 变异单模块
- top 候选完整 Val 复测；TPE ≤ 30 trials
- 产出：`evolution/best_prompts.json` → sdc_evolved 加载

**Fitness（sdc_full / sdc_evolved）：**

```
0.70·obj_acc + 0.15·cls_acc + 0.10·plan_valid + 0.05·(1−norm_cost)
```

---

## 9. 评测与报告

### 9.1 正确性

`|ObjVal − Label-objective| / max(1, |GT|) < 1e−4`

### 9.2 日志 schema

| 文件 | 字段要点 |
|------|----------|
| `instances.jsonl` | instance_id, gold_type, pred_type, data_plan, code, status, stages |
| `calls.jsonl` | stage, tokens, cost_usd, cost_status |
| `scored.csv` | correct_optimal, solve_error |

### 9.3 报告

`py sdc/run.py report` → `reports/`

| 文件 | 内容 |
|------|------|
| `final_overview.csv` | 四组准确率、分母、成本 |
| `accuracy_by_type.csv` | method × Problem Type（含 type_family） |
| `rag_metrics.csv` | Val/Test 检索质量 |
| `evolution_report.json` | 自进化成本与最优配置 |
| `reproducibility.json` | config hash、seed、model |

成本：API 未返回 usage 时标 `estimated`；未填单价时标 `missing_price`。

---

## 10. 与原文基线对比

### 10.1 原文 LEAN-LLM-OPT 热路径（本仓库不修改）

```
分类(ReAct+FileQA) → Few-Shot + CSVQA(FAISS行) → get_code()字面量
```

### 10.2 对照表

| 维度 | 原文 | SDC-OR |
|------|------|--------|
| 取数 | CSVQA top-k 行 | schema + data_plan + pandas |
| 数值进 prompt | 是 | **否** |
| 代码 | LLM 抄系数 | 模板 + read_csv |
| RAG | 含 user_csv 行 | 仅结构范例 (BM25) |
| fallback | CSVQA | **无**（plan_invalid） |

/vendor/ 中的 `leanopt_exp.py`、`score_runs.py` 仅为 **日志格式与评分兼容**，见 [NOTICE](../NOTICE)。

---

## 11. 术语表与 FAQ

| 术语 | 解释 |
|------|------|
| SDC | Schema-Driven Codegen |
| Oracle Type | sdc_oracle 用 GT 题型代替 LLM 分类 |
| UFLP | benchmark 标签；实现上归一化为 FLP 模板族 |
| plan_invalid | Data Plan 未通过 Verifier，计失败 |

**Q：还需要人工标注 Type 吗？**  
A：不需要。101 题 `Problem Type` 已全标注；sdc_oracle 直接用作 oracle。

**Q：原 lean-llm-opt-main 会被改吗？**  
A：不会。本仓库为独立剥离版；上游保持只读对照。

**Q：详细扩展写在哪里？**  
A：继续在本文件（`docs/GUIDE.md`）追加章节；README 与 QUICKSTART 保持精简。

---

## 12. 变更日志

| 日期 | 更新 |
|------|------|
| 2026-08-03 | 自 lean-llm-opt-main 剥离为独立仓库 sdc-or |
| 2026-08-03 | 原「项目理解.md」重组为本 GUIDE（学术文档结构） |
| 2026-08-03 | UFLP→FLP 路由、三表 UFLP 模板、RA 双表 heuristic |

---

## 附录：复现命令速查

```bash
py sdc/run.py preflight
py sdc/run.py split
py -m pytest sdc/tests/test_offline.py -v
py sdc/run.py dry-run
# 正式实验需 DEEPSEEK_API_KEY + Gurobi
py sdc/run.py run --experiment bare_codegen --split test
# ... sdc_oracle, sdc_full, evolve, sdc_evolved
py sdc/run.py score && py sdc/run.py report
```