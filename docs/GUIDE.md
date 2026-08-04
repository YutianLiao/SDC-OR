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
| 混合 benchmark（301 题） | `Test_Dataset/combined-benchmark.csv` |
| Large-Scale-OR（101） | `Test_Dataset/Large-scale-or/` |
| IndustryOR / OR-Space Build | `Test_Dataset/IndustryOR/`、`Test_Dataset/OR-Space/` |
| 切分与报告 | `sdc/splits.json`、`reports/` |

---

## 2. 核心概念

| 概念 | 含义 |
|------|------|
| **Schema** | 每题 CSV 的 path / columns / dtypes / n_rows / head(3)，**不含全表数值** |
| **Data Plan** | LLM 输出的 JSON：表角色、列绑定 `bindings`、`row_filter` |
| **Model Spec** | LLM 输出的 JSON：目标方向、变量域、约束结构（无系数） |
| **Template CodeGen** | Jinja2 按题型渲染 `read_csv` + `quicksum` 的 Gurobi 脚本 |
| **Oracle Type** | sdc_oracle：直接用主表 `Problem Type` 列路由，不跑 LLM 分类；LSOR 为原始标注，外部集为 `rules_v1` 推断 |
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
  pipeline.py    # Schema、Planner、Verifier、Modeler、Agentic 编排
  retrieval.py   # BM25 + Embedding + RRF + Rerank
  templates.py   # JSON Schema + Jinja2 题型模板
  evolve.py      # Val-only GEPA + GP-EI
  bo.py          # RBF-GP + Expected Improvement
  scoring.py     # Gurobi ObjVal match for evolve fitness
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
    ├─ legacy_bm25 ─────────────────────────────┐
    │     Query → BM25 → 单次 Planner            │
    │                                           │
    └─ agentic_* ───────────────────────────────┤
          Draft（无检索）                         │
            → retrieval_query（结构文本）         │
            → BM25[+Emb→RRF][+Rerank]            │
            → Refine（带范例，Verifier 重试）     │
                                                ▼
Verifier / never_abort fallback
    │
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

默认入口：`Test_Dataset/combined-benchmark.csv`（301 行 = IndustryOR 100 + OR-Space Build 100 + Large-Scale-OR 101）。
子表仍保留：`Large-scale-or-101.csv`、`IndustryOR-100.csv`、`OR-Space-Build-100.csv`。

| 列 | 含义 |
|----|------|
| `Problem Type` | 题型（LSOR 已标注；外部集由转换器 `rules_v1` 推断） |
| `Query` | 自然语言题面 |
| `Dataset_address` | 1~N 个 CSV 路径，换行分隔（prose_only 可为空） |
| `Label-objective` | GT 最优目标值 |
| `Label-model` | GT 数学模型（外部集可能为空） |
| `source` | `industry_or` / `or_space_build` / `large_scale_or` |
| `instance_uid` | 跨源稳定 ID |

外部数据转换：`python sdc/run.py convert-external-or`（缓存 `.cache/sdc-or/`；OR-Space 仅 Build）。

### 4.2 题型分布（Large-Scale-OR 101 题）

| Type | 约题数 | 说明 |
|------|--------|------|
| NRM | 25 | 单表，Revenue/Demand/Inventory |
| RA | 22 | 通常 products + capacity 两表 |
| UFLP | 14 | 三表；主表标签 UFLP，**路由到 FLP 模板** |
| TP | 9 | demand + supply + cost 三表 |
| AP | 5 | 分配/成本矩阵 |
| Others | 8 | 排班、背包、TSP 等非标 |

> **注意**：LSOR 101 条逻辑 instance / ~83 套物理 CSV——同一数据目录可对应多条不同 Query；`instance_id` 必须用 DataFrame **原始 index**。

### 4.3 Train / Val / Test 切分

默认模式：`split.mode = external_plus_lsor`（`sdc/config.yaml`）。

```
seed = 20250101
IndustryOR (100)      → 全部 Train
OR-Space Build (100)  → 全部 Train
Large-Scale-OR (101)  → 组内分层 20% / 30% / 50%（train/val/test）
分组键 = Dataset_address 首文件父目录（同目录不跨集合）
```

典型规模：`train≈219  val≈31  test≈51`（LSOR 组舍入后约 19/31/51）。

| 集合 | 用途 |
|------|------|
| Train | BM25 语料 + 外部集结构范例（无数值数组） |
| Val | GEPA prompt 进化、GP-EI 搜参（仅 LSOR） |
| Test | 四组实验最终评估（**禁止**参与进化选择；仅 LSOR） |

生成：`python sdc/run.py convert-external-or` → `python sdc/run.py split` → `sdc/splits.json`
回退旧行为：`split.mode: legacy_lsor_only`（仅 LSOR 60/20/20）。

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

### 8.1 模式总览

`sdc/config.yaml` → `rag.mode`：

| mode | 流程 | 说明 |
|------|------|------|
| `legacy_bm25`（默认） | Query → BM25 → 单次 Planner | 与历史实验完全兼容 |
| `agentic_bm25` | Draft → BM25(draft-query) → Refine | Generate-then-Retrieve，仍只用 BM25 |
| `agentic_hybrid` | Draft → BM25+Embedding → RRF → Refine | 本地 sentence-transformers + FAISS |
| `agentic_hybrid_rerank` | 上式 + Cross-Encoder 精排 | 默认模型 `ms-marco-MiniLM-L-6-v2` |

**Agentic 检索 query** 由 Draft 拼出（结构文本，不含 CSV 全表数值）：

```
Problem type / Query(前 N 字) / Bindings / Tables / Constraints / Sense
```

实现：`sdc/retrieval.py`（HybridRetriever）+ `sdc/pipeline.py`（`plan_draft` / `build_retrieval_query` / `plan_refine`）。

### 8.2 缓存与降级

- Embedding 向量缓存目录：`.cache/sdc-or/`（gitignore）
- Embedding 加载/推理失败 → 仅 BM25，并记入 `retrieval_degradations`
- Rerank 失败 → 保留 RRF 顺序
- 与 `never_abort_stages` 对齐：Draft 失败用启发式 plan 继续检索与 Refine

### 8.3 语料与防泄漏

- **语料**：仅 Train（Query + Type + Label-model 摘要 → 结构范例）
- **检索**：可选按 Type 过滤 + top-k（默认 k=2）；`recall_k` / `rrf_k` 控制混合召回
- **防泄漏**：exclude 当前 `instance_id`；Test/Val 不进语料

### 8.4 离线指标

`reports/rag_metrics.csv`：

- legacy：Query 直检的 Recall@k / MRR / type_purity
- 当前 mode：可用 draft-query 再算一轮，便于对照

实例日志 `extra` 另含：`draft_plan`、`retrieval_query`、`hits_bm25/emb/fused/reranked`、`refine_used_examples`、阶段耗时。

### 8.5 GEPA 风格 Prompt 进化（仅 Val）

- **individual**：`{classifier, data_planner, data_planner_draft, data_planner_refine, modeler}` + RAG 超参
- **GP-EI（RBF 核）** 可搜：`top_k, recall_k, rrf_k, mode, draft.query_char_limit, rerank.enabled, bm25_k1/b, planner_retries`（后两项在 BO 内部编码为 `query_char_limit`、`rerank_enabled`）
- 最多 12 child；coverage-Pareto 选父代；top 候选完整 Val 复测；BO ≤ 30 trials（`max_bo_trials`）
- fitness 中的 `obj_acc`：**真实调用 Gurobi**，与 `score_runs` 相同相对误差判据（`--dry-run` 时关闭）
- 产出：`evolution/best_prompts.json` → sdc_evolved 加载
- metadata 额外记录 `draft_ok_rate` / `draft_to_refine_change_rate` / `objective_accuracy`

**Fitness（`evolve` 选择 `sdc_evolved` 候选时）：**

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

`python sdc/run.py report` → `reports/`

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
| RAG | 含 user_csv 行 | 结构范例；支持 legacy BM25 / Agentic Hybrid |
| fallback | CSVQA | never_abort 启发式 plan / stub |

/vendor/ 中的 `leanopt_exp.py`、`score_runs.py` 仅为 **日志格式与评分兼容**，见 [NOTICE.md](../NOTICE.md)。

---

## 11. 术语表与 FAQ

| 术语 | 解释 |
|------|------|
| SDC | Schema-Driven Codegen |
| Oracle Type | sdc_oracle 用主表 `Problem Type` 列代替 LLM 分类 |
| UFLP | benchmark 标签；实现上归一化为 FLP 模板族 |
| plan_invalid | Data Plan 未通过 Verifier，计失败 |

**Q：还需要人工标注 Type 吗？**  
A：默认混合 benchmark 不需要额外标注。LSOR 的 101 题保留原始 `Problem Type`；IndustryOR 与 OR-Space Build 在转换时由确定性 `rules_v1` 推断。sdc_oracle 直接读取这列路由，因此它不是外部集上的人工金标实验。

**Q：原 lean-llm-opt-main 会被改吗？**  
A：不会。本仓库为独立剥离版；上游保持只读对照。

**Q：详细扩展写在哪里？**  
A：继续在本文件（`docs/GUIDE.md`）追加章节；README 与 QUICKSTART 保持精简。

---

## 12. 变更日志

| 日期 | 更新 |
|------|------|
| 2026-08-04 | 进化接入真实 Gurobi；RAG 超参改为 RBF-GP + EI |
| 2026-08-04 | IndustryOR + OR-Space Build 转换；combined-benchmark；external_plus_lsor 切分 |
| 2026-08-03 | 自 lean-llm-opt-main 剥离为独立仓库 sdc-or |
| 2026-08-03 | 原「项目理解.md」重组为本 GUIDE（学术文档结构） |
| 2026-08-03 | UFLP→FLP 路由、三表 UFLP 模板、RA 双表 heuristic |

---

## 附录：复现命令速查

```bash
python sdc/run.py convert-external-or   # 首次或更新外部集
python sdc/run.py preflight
python sdc/run.py split
python -m pytest sdc/tests/test_offline.py -v
python sdc/run.py dry-run
# 正式实验需 DEEPSEEK_API_KEY + Gurobi
python sdc/run.py run --experiment bare_codegen --split test
# ... sdc_oracle, sdc_full, evolve, sdc_evolved
python sdc/run.py score && python sdc/run.py report
```