# NOTICE — Unified dataset contract

## Sources (两源，无 OR-Space)

| Source | 文件 | Ingest |
|---|---|---|
| **LSOR** | `Test_Dataset/Large-scale-or/Large-scale-or-101.csv` | LLM 改写 label → unified |
| **IndustryOR** | `IndustryOR.json`（repo 根目录） | LLM 抽表 + plan/ir |

OR-Space 与 IndustryOR 重复，**不再摄入**。

## LLM Ingest（推荐）

脚本：`scripts/llm_unify_ingest.py`  
 checkpoint：`Test_Dataset/unified/llm_ingest_checkpoint.jsonl`  
 产出：`Test_Dataset/unified/benchmark.csv` + `data/<instance_id>/`

```bash
export DEEPSEEK_API_KEY=sk-...

# 1) 试跑 2 条（不调 API）
python scripts/llm_unify_ingest.py --source lsor --limit 2 --dry-run

# 2) LSOR 全量（101 条，断点续跑）
python scripts/llm_unify_ingest.py --source lsor --resume

# 3) IndustryOR 全量（100 条）
python scripts/llm_unify_ingest.py --source industryor --resume

# 4) 仅从 checkpoint 合并 benchmark（不重跑 LLM）
python scripts/llm_unify_ingest.py --source merge

# 5) 重新切分 + 实验
python sdc/run.py split
```

失败记录在 checkpoint 里 `status=fail`；可删对应行后 `--resume` 重跑。

## Benchmark 字段

- `instance_id`, `source`（`lsor` / `industryor`）
- `Query`, `Dataset_address`, `Label-objective`
- `Label-model`: `{data_plan, model_ir}`（无 `problem_type`）
- `structure_doc`: `{query, bindings, constraints}`

## 实验矩阵

`bare_codegen` | `sdc_rag_joint` | `sdc_rag` | `sdc_evolved`  
核心消融：`sdc_rag` vs `sdc_rag_joint`
