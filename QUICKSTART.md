# SDC-OR 快速启动

本指南帮助你在 **10 分钟内**完成环境检查与离线验证。架构见 [`docs/GUIDE.md`](docs/GUIDE.md)，实现细节见 [`docs/LEARNING.md`](docs/LEARNING.md)。

---

## 环境要求

| 组件 | 版本 / 说明 |
|------|-------------|
| Python | 3.10+ |
| Gurobi | 需有效 license（正式评分时） |
| DeepSeek API | OpenAI 兼容接口（正式实验时） |

---

## 1. 克隆与安装

```bash
git clone <your-repo-url> sdc-or
cd sdc-or

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 2. 配置 API Key（正式跑实验时需要）

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-..."
```

```bash
# Linux / macOS
export DEEPSEEK_API_KEY="sk-..."
```

模型与端点已在 `sdc/config.yaml` 中预设为 `deepseek-v4-flash` + `https://api.deepseek.com/v1`，一般无需修改。

---

## 3. 预检与数据切分

**务必在仓库根目录 `sdc-or/` 下运行所有命令。**

```bash
py sdc/run.py preflight --allow-missing-key   # 无 key 时可先检查数据与目录
py sdc/run.py split                           # 生成 sdc/splits.json (60/20/20)
```

预期输出：`train=55  val=21  test=25`（共 101 题）。

---

## 4. 离线验证（无需 API、无需 Gurobi 亦可跑大部分）

```bash
py -m pytest sdc/tests/test_offline.py -v
py sdc/run.py dry-run --limit 3
py sdc/run.py smoke
```

`dry-run` 使用 mock LLM，验证 pipeline 与日志结构；**不代表最终准确率**。

---

## 5. 四组实验（Test 集，需 API + Gurobi）

```bash
py sdc/run.py run --experiment bare_codegen --split test
py sdc/run.py run --experiment sdc_oracle --split test
py sdc/run.py run --experiment sdc_full --split test

py sdc/run.py evolve                              # 仅 Val，GEPA + TPE
py sdc/run.py run --experiment sdc_evolved --split test

py sdc/run.py score
py sdc/run.py report
```

支持断点续跑：`--resume`。

---

## 6. 产物在哪里？

| 路径 | 内容 |
|------|------|
| `runs/<run_id>/instances.jsonl` | 每题 query、plan、code、token/cost |
| `runs/<run_id>/scored.csv` | Gurobi 求解 vs 真值 |
| `reports/final_overview.csv` | 四组实验总准确率与成本 |
| `reports/accuracy_by_type.csv` | 按 Problem Type 分层 |
| `reports/rag_metrics.csv` | BM25 Recall@k、MRR |
| `evolution/best_prompts.json` | sdc_evolved 使用的进化 prompts |

---

## 7. 实验一览

| ID | 分类 | RAG | 自进化 | 说明 |
|----|:----:|:---:|:------:|------|
| bare_codegen | ✗ | ✗ | ✗ | 单次 LLM 直接生成 Gurobi 代码 |
| sdc_oracle | ✗ | ✓ | ✗ | Gold Type 路由 + SDC |
| sdc_full | ✓ | ✓ | ✗ | BM25 分类 + 完整 SDC |
| sdc_evolved | ✓ | ✓ | ✓ | sdc_full + Val 进化 prompts/RAG |

---

## 常见问题

**CSV 找不到**  
→ 确认在仓库根目录运行，且存在 `Test_Dataset/Large-scale-or/`。

**`gurobipy` 导入失败**  
→ 安装 Gurobi 并激活 license；`preflight` 会提示。

**成本显示 `missing_price`**  
→ 在 `sdc/config.yaml` 的 `pricing` 中填写 DeepSeek 单价；否则只报告 token 数。

**想了解原理与实现**  
→ 架构 [`docs/GUIDE.md`](docs/GUIDE.md)；代码级讲解 [`docs/LEARNING.md`](docs/LEARNING.md)。

---

## 下一步

- 架构与数据契约：[`docs/GUIDE.md`](docs/GUIDE.md)
- 实现学习笔记：[`docs/LEARNING.md`](docs/LEARNING.md)
- 许可证与 vendor 说明：[`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)
