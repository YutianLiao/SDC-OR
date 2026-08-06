# SDC-OR 快速启动

在仓库根目录执行以下命令。

## 安装

需要 Python 3.10+。正式运行还需要 Gurobi license 和 DeepSeek API Key。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk-...
```

Windows PowerShell：

```powershell
.venv\Scripts\activate
$env:DEEPSEEK_API_KEY = "sk-..."
```

模型、端点和实验配置位于 `sdc/config.yaml`。

## 验证

```bash
python -m pytest sdc/tests -q
python sdc/run.py dry-run --limit 3
python sdc/run.py smoke
```

`dry-run` 和默认 `smoke` 不调用 API 或 Gurobi。

## 运行实验

聚焦五臂评测：

```bash
python sdc/run.py preflight --check-ir
python sdc/run.py split
for exp in bare_codegen sdc_rag_joint sdc_rag sdc_evolved; do
  python sdc/run.py run --experiment "$exp" --split test --workers 8
done
python sdc/run.py evolve --workers 8
python sdc/run.py run --experiment sdc_evolved --split test --workers 8
python sdc/run.py score --workers 8
python sdc/run.py report
```

默认按实例并发（`common.max_workers: 8`）。可用 `--workers N` 或环境变量 `SDC_MAX_WORKERS` 覆盖；`1` 表示串行。`run` / `smoke` / `evolve`（Val 内评测）/ `score` / `rag-survey --judge` 均支持。

`--resume` 可继续已有实验。单独进化或检索调研：

```bash
python sdc/run.py evolve --workers 8
python sdc/run.py run --experiment sdc_evolved --split test
python sdc/run.py rag-survey --split val
```

可用实验由 `sdc/config.yaml` 的 `experiments` 定义。数据 LLM ingest：

```bash
python scripts/llm_unify_ingest.py --source both --loop --workers 8
```

`--loop` 自动跳过已 ok 的条目并重试 fail/error，默认最多 10 轮（`--max-rounds`）。

基准文件为 `Test_Dataset/Large-scale-or/Large-scale-or-101.csv`。切分写入 `sdc/splits.json`。
