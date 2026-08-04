# SDC-OR 实现指南

## 流程

```text
Query + CSV → Schema → [分类] → Data Plan → 校验 → model_ir → Gurobi 代码 → 评分
```

LLM 负责题意、列绑定和约束配方；代码在运行时通过 `pandas.read_csv` 读取完整 CSV。当前默认代码生成模式为 `ir_recipes`，当前默认检索模式为 `agentic_hybrid_rerank`。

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

基准为 `Test_Dataset/Large-scale-or/Large-scale-or-101.csv`。主表使用：

| 列 | 用途 |
|---|---|
| `Query` | 自然语言题面 |
| `Dataset_address` | 一到多个 CSV 相对路径 |
| `Problem Type` | 题型标签 |
| `Label-objective` | 目标值真值 |
| `Label-model` | 金标结构 |

`python sdc/run.py split` 依据题型和首个数据文件的父目录进行组级切分，结果写入 `sdc/splits.json`。Train 仅用于检索语料，Val 用于进化和搜参，Test 用于评测。

## 数据契约

`data_plan` 描述表角色、列绑定和可选行过滤：

```json
{
  "problem_type": "NRM",
  "tables": [{"file_index": 0, "role": "products"}],
  "bindings": {
    "obj_coeff": {"file_index": 0, "column": "Revenue"}
  },
  "row_filter": null
}
```

`model_ir` 由目标方向、变量、目标系数绑定和闭集约束配方组成。支持的配方定义在 `sdc/ir_codegen.py` 的 `KNOWN_RECIPES`。Verifier 会拒绝不存在的列、无效过滤条件、未知配方和无效 binding。

## 实验

| 实验 | 行为 |
|---|---|
| `bare_codegen` | 单次 LLM 直接生成代码 |
| `sdc_oracle` | 无分类和无题型路由的 SDC |
| `sdc_typed_oracle` | 使用基准题型标签路由 |
| `sdc_full` | 分类、检索和 SDC |
| `sdc_evolved` | 加载 Val 集进化结果 |
| `sdc_*_joint` | 联合生成 Data Plan 与 model_ir |
| `codegen_legacy` / `codegen_ir` | 两种代码生成模式的对照 |

```bash
python sdc/run.py preflight --check-ir
python sdc/run.py run --experiment sdc_full --split test
python sdc/run.py evolve
python sdc/run.py score
python sdc/run.py report
```

实例级并发由 `common.max_workers`（默认 8）控制，可用 `--workers` 或 `SDC_MAX_WORKERS` 覆盖。`run` / `smoke` / `evolve`（单次 Val 评测内部）/ `score` / `rag-survey --judge` 会并行处理多题；子代与 BO trial 仍串行，避免候选互相干扰。日志按输入顺序写入。若 API 限流或 Gurobi 席位不足，把 workers 调低。

`score` 写入每次运行的 `scored.csv`，`report` 汇总到 `reports/`。目标值正确性使用：

```text
abs(ObjVal - Label-objective) / max(1, abs(Label-objective)) < 1e-4
```

## RAG 与进化

检索语料只来自 Train。`legacy_bm25` 使用题面查询；`agentic_*` 先构造结构化草稿查询。向量或重排组件不可用时会降级，并在运行日志中记录原因。

进化只在 Val 集评估。fitness 为各题型目标正确率的几何平均 `Obj*`；父代选择使用 `(Cls*, Plan*, Obj*)` 的 Pareto 前沿。结果写入 `evolution/`。

## 运行产物

| 路径 | 内容 |
|---|---|
| `runs/<run_id>/instances.jsonl` | 单题输入、结构、生成代码与阶段日志 |
| `runs/<run_id>/scored.csv` | 求解结果与正确性 |
| `reports/` | 实验和检索汇总 |
| `evolution/` | prompts、候选与进化报告 |
