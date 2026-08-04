# SDC-OR

**Schema-Driven Codegen for Large-Scale Operations Research**

将自然语言 + CSV 优化题自动建模为 Gurobi 代码，并在 [Large-Scale-OR](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027) 101 题 benchmark 上运行 **四组可复现消融实验**。

基于 [LEAN-LLM-OPT](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5329027) 二次开发，原仓库可保持不动；本仓库为独立发行版。

---

## 亮点

- **Schema-Driven Codegen (SDC)**：LLM 只产出列绑定与模型结构，系数由 `pandas.read_csv` + Jinja2 模板生成
- **四组消融实验**：裸 LLM / Oracle-Type SDC / 全 pipeline / 自进化 pipeline
- **BM25 RAG**：无需 embedding 第二个 API key
- **可复现切分**：固定 seed 的 60/20/20 Train/Val/Test，按题型与数据目录分组防泄漏
- **完整日志**：token、成本、分阶段 latency、按题型报告

---

## 快速开始

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk-...
py sdc/run.py preflight
py sdc/run.py split
py -m pytest sdc/tests/test_offline.py -v
```

详细步骤（中文）：**[QUICKSTART.md](QUICKSTART.md)**

---

## 文档

| 文档 | 适合读者 | 内容 |
|------|----------|------|
| **[QUICKSTART.md](QUICKSTART.md)** | 想立刻跑起来 | 安装、配置、命令、产物说明 |
| **[docs/GUIDE.md](docs/GUIDE.md)** | 想深入理解 | 架构、JSON 契约、实验设计、RAG/GEPA、与原文基线对比 |
| **[docs/LEARNING.md](docs/LEARNING.md)** | 想读懂实现 | 逐模块逻辑、BM25/进化/TPE 等代码级讲解 |

> **详细介绍、扩展阅读、面试级细节** 请写入 [`docs/GUIDE.md`](docs/GUIDE.md)，README 仅作入口索引。

---

## 仓库结构

```
sdc-or/
├── sdc/                 # 核心 Python 包（CLI、pipeline、模板、进化）
├── vendor/              # 复现用上游工具（见 NOTICE）
├── Test_Dataset/        # Large-Scale-OR 101 题 + CSV
├── runs/                # 实验日志（gitignore）
├── reports/             # 聚合报告（gitignore）
├── evolution/           # 自进化产物（gitignore）
├── QUICKSTART.md
├── docs/GUIDE.md
├── LICENSE              # MIT（sdc/ 新代码）
└── NOTICE               # vendor 与 benchmark 归属说明
```

---

## 四组实验

| 实验 | 命令示例 |
|------|----------|
| bare_codegen（裸 LLM） | `py sdc/run.py run --experiment bare_codegen --split test` |
| sdc_oracle（Gold Type + SDC） | `py sdc/run.py run --experiment sdc_oracle --split test` |
| sdc_full（分类 + 全流水线） | `py sdc/run.py run --experiment sdc_full --split test` |
| sdc_evolved（进化后） | `py sdc/run.py evolve` 然后 `... sdc_evolved` |

汇总：`py sdc/run.py report`

---

## 许可

- **`sdc/` 新代码**： [MIT License](LICENSE)
- **`vendor/` 与 benchmark 数据**：见 [NOTICE](NOTICE)，仅作复现用途，版权归原 LEAN-LLM-OPT 作者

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

## 与 `lean-llm-opt-main` 的关系

本仓库从 `lean-llm-opt-main/sdc_experiment/` **剥离**而来（策略 A：vendor + 数据一并打包）。原 notebook 与 CSVQA 热路径**未修改**；对照实验请仍使用上游仓库。