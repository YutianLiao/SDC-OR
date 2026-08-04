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

## 3. 外部集转换、预检与切分

**务必在仓库根目录 `sdc-or/` 下运行所有命令。**

```bash
# 首次：从 HuggingFace 拉取并转换 IndustryOR + OR-Space Build，生成 combined-benchmark。
# 这些外部数据在克隆后需要网络访问 HuggingFace 才能生成。
python sdc/run.py convert-external-or

# 正式实验前：检查 API Key、数据、切分与可用的 Gurobi license
python sdc/run.py preflight
python sdc/run.py split                           # external_plus_lsor → sdc/splits.json
```

预期输出：`train=219  val=31  test=51`（共 301 题；IndustryOR/OR-Space 全进 train；LSOR 因组级切分为 19/31/51，对应目标比例 20/30/50）。

---

## 4. 纯离线验证（无需 API、无需 Gurobi）

如果尚未配置有效的 Gurobi license，可跳过上节的 `preflight`，直接执行：

```bash
python -m pytest sdc/tests/test_offline.py -v
python sdc/run.py dry-run --limit 3
python sdc/run.py smoke
```

`dry-run` 使用 mock LLM，验证 pipeline 与日志结构；**不代表最终准确率**。

---

## 5. 四组实验（Test 集，需 API + Gurobi）

```bash
python sdc/run.py run --experiment bare_codegen --split test
python sdc/run.py run --experiment sdc_oracle --split test
python sdc/run.py run --experiment sdc_full --split test

python sdc/run.py evolve                              # 仅 Val，GEPA + GP-EI（真实 Gurobi）
python sdc/run.py run --experiment sdc_evolved --split test

python sdc/run.py score
python sdc/run.py report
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
| sdc_oracle | ✗ | ✓ | ✗ | 主表 `Problem Type` 路由 + SDC |
| sdc_full | ✓ | ✓ | ✗ | BM25 分类 + 完整 SDC |
| sdc_evolved | ✓ | ✓ | ✓ | sdc_full + Val 进化 prompts/RAG |

---

## 常见问题

**CSV 找不到**  
→ 确认在仓库根目录运行。若缺少 `combined-benchmark.csv`、`Test_Dataset/IndustryOR/` 或 `Test_Dataset/OR-Space/`，先执行 `python sdc/run.py convert-external-or`。

**`gurobipy` 导入失败**  
→ 安装 Gurobi 并激活 license；`preflight` 会提示。

**成本显示 `missing_price`**  
→ 在 `sdc/config.yaml` 的 `model_profiles.deepseek.pricing` 下填写 `input_per_1m` 与 `output_per_1m`；否则只报告 token 数。

**想了解原理与实现**  
→ 架构 [`docs/GUIDE.md`](docs/GUIDE.md)；代码级讲解 [`docs/LEARNING.md`](docs/LEARNING.md)。

---

## 下一步

- 架构与数据契约：[`docs/GUIDE.md`](docs/GUIDE.md)
- 实现学习笔记：[`docs/LEARNING.md`](docs/LEARNING.md)
- 许可证与第三方说明：[`LICENSE.txt`](LICENSE.txt)、[`NOTICE.md`](NOTICE.md)
