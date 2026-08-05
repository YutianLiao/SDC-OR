# SDC-OR

将 Large-Scale-OR 的自然语言题面和 CSV 数据转换为可执行的 Gurobi 模型。LLM 仅输出列绑定和闭集 `model_ir`；生成代码在运行时读取 CSV。

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk-...
python sdc/run.py preflight
python sdc/run.py split
python -m pytest sdc/tests -q
```

详细运行步骤见 [QUICKSTART.md](QUICKSTART.md)，实现与数据契约见 [docs/GUIDE.md](docs/GUIDE.md)。

## 主要命令

```bash
for exp in bare_codegen sdc_oracle sdc_full sdc_full_joint; do
  python sdc/run.py run --experiment "$exp" --split test --workers 8
done
python sdc/run.py evolve --workers 8
python sdc/run.py run --experiment sdc_evolved --split test --workers 8
python sdc/run.py score --workers 8
python sdc/run.py report
```

默认实例并发见 `common.max_workers`（可用 `--workers` / `SDC_MAX_WORKERS`）。实验矩阵为 `bare_codegen`、`sdc_oracle`、`sdc_full`、`sdc_full_joint`、`sdc_evolved`；RAG 与模型配置在 `sdc/config.yaml`。产物写入 `runs/`、`reports/` 和 `evolution/`。

## 目录

- `sdc/`：CLI、流水线、检索、IR 代码生成和进化。
- `Test_Dataset/Large-scale-or/`：101 题基准及 CSV。
- `vendor/`：兼容的日志与评分工具。

## 许可

`sdc/` 采用 [MIT License](LICENSE.txt)。第三方代码和数据的来源与限制见 [NOTICE.md](NOTICE.md)。
