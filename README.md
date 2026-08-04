# SDC-OR

**Schema-Driven Codegen for Large-Scale Operations Research**

将自然语言 + CSV 优化题自动建模为 Gurobi 代码，并在混合 benchmark（IndustryOR 100 + OR-Space Build 100 + Large-Scale-OR 101，共 301 题）上运行 **四组可复现消融实验**。

基于 [LEAN-LLM-OPT](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027) 二次开发，原仓库可保持不动；本仓库为独立发行版。

---

## 亮点

- **Schema-Driven Codegen (SDC)**：LLM 只产出列绑定与模型结构，系数由 `pandas.read_csv` + Jinja2 模板生成
- **四组消融实验**：裸 LLM / Oracle-Type SDC / 全 pipeline / 自进化 pipeline
- **混合检索 RAG**：BM25，且可选语义向量、RRF 融合与重排
- **可复现切分**：外部 200 题全部用于 Train；Large-Scale-OR 按数据目录分组，并按约 20/30/50 切分 Train/Val/Test
- **完整日志**：token、成本、分阶段 latency、按题型报告

---

## 快速开始

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk-...
python sdc/run.py convert-external-or  # 首次下载并转换外部数据
python sdc/run.py preflight --allow-missing-key
python sdc/run.py split
python -m pytest sdc/tests/test_offline.py -v
```

详细步骤（中文）：**[QUICKSTART.md](QUICKSTART.md)**

---

## 文档

| 文档 | 适合读者 | 内容 |
|------|----------|------|
| **[QUICKSTART.md](QUICKSTART.md)** | 想立刻跑起来 | 安装、配置、命令、产物说明 |
| **[docs/GUIDE.md](docs/GUIDE.md)** | 想深入理解 | 架构、JSON 契约、实验设计、RAG/GEPA、与原文基线对比 |
| **[docs/LEARNING.md](docs/LEARNING.md)** | 初学者或想读懂实现 | 从 BM25、混合检索、Jinja2 到 GEPA 和 GP-EI 的教程 |

> **详细介绍、扩展阅读、面试级细节** 请写入 [`docs/GUIDE.md`](docs/GUIDE.md)，README 仅作入口索引。

---

## 仓库结构

```
sdc-or/
├── sdc/                 # 核心 Python 包（CLI、pipeline、模板、进化）
├── vendor/              # 复现用上游工具（见 NOTICE.md）
├── Test_Dataset/        # 301 题混合 benchmark 与 CSV
├── runs/                # 实验日志（gitignore）
├── reports/             # 聚合报告（gitignore）
├── evolution/           # 自进化产物（gitignore）
├── QUICKSTART.md
├── docs/GUIDE.md
├── LICENSE.txt          # MIT（sdc/ 新代码）
└── NOTICE.md            # vendor 与 benchmark 归属说明
```

---

## 四组实验

| 实验 | 命令示例 |
|------|----------|
| bare_codegen（裸 LLM） | `python sdc/run.py run --experiment bare_codegen --split test` |
| sdc_oracle（表内 Type 路由 + SDC） | `python sdc/run.py run --experiment sdc_oracle --split test` |
| sdc_full（分类 + 全流水线） | `python sdc/run.py run --experiment sdc_full --split test` |
| sdc_evolved（进化后） | `python sdc/run.py evolve`，再执行 `python sdc/run.py run --experiment sdc_evolved --split test` |

汇总：`python sdc/run.py score && python sdc/run.py report`

---

## 许可

- **`sdc/` 新代码**： [MIT License](LICENSE.txt)
- **第三方代码与数据**：见 [NOTICE.md](NOTICE.md)；其中 IndustryOR 为 CC BY-NC 4.0，不可用于商业发布。

---

## 引用

若使用本仓库，请引用 LEAN-LLM-OPT 原论文，并说明 SDC-OR 改造：

```bibtex
@article{leanllmopt2025,
  title={LLM for Large-Scale Optimization Model Auto-Formulation},
  url={https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027}
}
```

---

## 与上游基线的关系

本仓库保留了 LEAN-LLM-OPT 兼容的日志与评分工具，并在 `sdc/` 中实现独立的 Schema-Driven Codegen 流水线。上游数据、代码与其许可边界见 [NOTICE.md](NOTICE.md)。