# SDC-OR 实现指南

## 流程

```text
Query + CSV → Schema → plan_draft → 多字段 RAG → plan_refine → model_ir → Gurobi 代码 → 评分
```

无分类、无题型路由。默认 RAG 模式为 `agentic_multifield_rerank`（query / bindings / constraints 三路 dense + BM25 + RRF + CrossEncoder）。

## 入口与模块

| 路径 | 职责 |
|---|---|
| `sdc/run.py` | CLI、切分、实验、评分和报告 |
| `sdc/parallel.py` | 实例级并发与 worker 解析 |
| `sdc/pipeline.py` | Schema、Planner、Verifier 与单题流水线 |
| `sdc/retrieval.py` | BM25、向量检索、RRF 与重排 |
| `sdc/ir_codegen.py` | `model_ir` 校验与代码生成 |
| `sdc/templates.py` | 数据计划 schema、兼容模板与回退 |
| `sdc/evolve.py` | Val 集 prompt 进化与 RAG 搜参 |
| `sdc/config.yaml` | 用户配置与实验定义 |

## 数据与切分

基准为 `Test_Dataset/unified/benchmark.csv`（LLM ingest 见 `scripts/llm_unify_ingest.py` 与 `NOTICE.md`）。主表字段：

| 列 | 用途 |
|---|---|
| `instance_id` | 稳定 ID |
| `source` | 数据来源（`lsor` / `industryor`），仅用于分层切分 |
| `Query` | 自然语言题面 |
| `Dataset_address` | CSV 相对路径 |
| `Label-objective` | 目标值真值 |
| `Label-model` | `{data_plan, model_ir}` JSON |
| `structure_doc` | `{query, bindings, constraints}` 与 RAG 同构 |

`python sdc/run.py split` 按 **source + 数据组** 分层 90/5/5，写入 `sdc/splits.json`。

## 数据契约

`data_plan` 描述表角色、列绑定和可选行过滤：

```json
{
  "tables": [{"file_index": 0, "role": "products"}],
  "bindings": {
    "obj_coeff": {"file_index": 0, "column": "Revenue"}
  },
  "row_filter": null
}
```

不含 `problem_type`。RAG 三字段由 `render_structure_fields(Query, data_plan, model_ir)` 生成。

`model_ir` 由目标方向、变量、目标系数绑定和闭集约束配方组成。支持的配方定义在 `sdc/ir_codegen.py` 的 `KNOWN_RECIPES`。Verifier 会拒绝不存在的列、无效过滤条件、未知配方和无效 binding。

## 实验

| 实验 | 行为 | 对照目的 |
|---|---|---|
| `bare_codegen` | 单次 LLM 直接生成代码 | 无结构基线 |
| `sdc_rag_joint` | 多字段 RAG + 联合 plan+model_ir | 有检索、plan/model 不分离 |
| `sdc_rag` | 多字段 RAG + 先 refine plan 再 modeler | 默认全链路；相对 joint 看分离增益 |
| `sdc_evolved` | Val 进化 prompts/RAG + 分离路径 | 进化上限 |

```bash
python sdc/run.py preflight --check-ir
python sdc/run.py split
for exp in bare_codegen sdc_rag_joint sdc_rag; do
  python sdc/run.py run --experiment "$exp" --split test --workers 8
done
python sdc/run.py evolve --workers 8
python sdc/run.py run --experiment sdc_evolved --split test --workers 8
python sdc/run.py score --workers 8
python sdc/run.py report
```

核心消融：**`sdc_rag` − `sdc_rag_joint`** 的 Obj / plan_valid / ir_valid 差。

实例级并发由 `common.max_workers`（默认 8）控制，可用 `--workers` 或 `SDC_MAX_WORKERS` 覆盖。`run` / `smoke` / `evolve`（单次 Val 评测内部）/ `score` / `rag-survey --judge` 会并行处理多题；子代与 BO trial 仍串行，避免候选互相干扰。日志按输入顺序写入。若 API 限流或 Gurobi 席位不足，把 workers 调低。

`codegen.hybrid_escape=true` 时仅在 IR 不可构造或渲染失败时触发 guided bare codegen（不再按 Others 题型逃逸）。

检索语料来自 Train 的 `structure_doc` 三字段。`BM25 ⊕ emb_query ⊕ emb_bindings ⊕ emb_constraints → RRF → CrossEncoder`。

进化只在 Val 集评估。fitness = `Obj*`；Pareto 用 `(Plan*, Ir*, Obj*)`（无 Cls*）。

## 运行产物

| 路径 | 内容 |
|---|---|
| `runs/<run_id>/instances.jsonl` | 单题输入、结构、生成代码与阶段日志 |
| `runs/<run_id>/scored.csv` | 求解结果与正确性 |
| `reports/` | 实验和检索汇总 |
| `evolution/` | prompts、候选与进化报告 |
