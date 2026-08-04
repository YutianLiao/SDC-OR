# 从零理解 SDC-OR：LLM、检索、模板与自进化

> **适合谁**：会一点 Python、知道 CSV 是表格文件，但还不熟悉 RAG、BM25、Jinja2、Gurobi 或贝叶斯优化的读者。
> **目标**：读完后，你不仅知道本项目“调用了什么”，还应理解每种技术解决什么问题、为什么这样组合，以及可以从哪段代码开始验证。
> **如何使用**：每章先读“概念”，再看“项目中的实现”。不必一开始就阅读全部源码。

---

## 目录

1. [先看全局：这个项目在解决什么](#1-先看全局这个项目在解决什么)
2. [最小背景：什么是运筹优化与 Gurobi](#2-最小背景什么是运筹优化与-gurobi)
3. [为什么不能直接让 LLM 读完整张 CSV](#3-为什么不能直接让-llm-读完整张-csv)
4. [SDC：让 LLM 负责结构，让程序负责数值](#4-sdc让-llm-负责结构让程序负责数值)
5. [检索增强生成 RAG：先找范例，再回答](#5-检索增强生成-rag先找范例再回答)
6. [BM25：不依赖向量模型的关键词检索](#6-bm25不依赖向量模型的关键词检索)
7. [混合检索：BM25、向量、RRF 与重排](#7-混合检索bm25向量rrf-与重排)
8. [把不可靠的文本变成可靠输入：JSON、校验与重试](#8-把不可靠的文本变成可靠输入json校验与重试)
9. [Jinja2：为什么代码生成要用模板](#9-jinja2为什么代码生成要用模板)
10. [自进化：GEPA 风格 Prompt 搜索](#10-自进化gepa-风格-prompt-搜索)
11. [超参搜索：从 TPE 思想到 GP-EI 贝叶斯优化](#11-超参搜索从-tpe-思想到-gp-ei-贝叶斯优化)
12. [实验如何避免自欺欺人：切分、评分与报告](#12-实验如何避免自欺欺人切分评分与报告)
13. [建议的源码阅读路线](#13-建议的源码阅读路线)
14. [术语表与常见误解](#14-术语表与常见误解)

---

## 1. 先看全局：这个项目在解决什么

### 1.1 输入与输出

一条优化题通常包含：

- **题面（Query）**：例如“选择生产多少种产品，使利润最大且不超过机器工时”；
- **数据表（CSV）**：产品利润、工时、库存等数值；
- **标准答案（Label-objective）**：该题的最优目标值，用于评测。

目标是把前两者转成一段可执行的 Python + Gurobi 代码，并让其求出的目标值与标准答案一致。

```text
自然语言题面 + CSV 数据
        ↓
理解“每列表示什么、约束是什么”
        ↓
生成 Gurobi 优化模型
        ↓
求解并得到目标值
```

### 1.2 SDC-OR 的核心分工

项目的名称是 **Schema-Driven Codegen（SDC，模式驱动代码生成）**。它把工作拆开：

| 谁负责 | 做什么 | 原因 |
|---|---|---|
| LLM | 理解题意、识别列含义、选择约束结构 | 擅长语言与抽象推理 |
| Python 模板 | `read_csv`、循环、读取真实数值、拼 Gurobi 表达式 | 确定、可复现，不会抄错数字 |
| Gurobi | 真正求最优解 | 专业求解器比 LLM 可靠 |

完整链路如下：

```text
Query + CSV 路径
  → Schema（列名、类型、少量样例）
  → 可选分类（这是运输、分配还是选址问题？）
  → Data Plan（哪张表、哪一列扮演什么角色？）
  → Verifier（列名和过滤条件合法吗？）
  → Model Spec（目标与约束的抽象描述）
  → Jinja2 模板渲染 Python/Gurobi
  → Gurobi 求解
  → 与标准目标值比较
```

### 1.3 只需知道的一份项目地图

| 文件 | 初学时把它理解为 |
|---|---|
| `sdc/run.py` | 命令行入口，负责串联“切分、运行、进化、评分” |
| `sdc/pipeline.py` | 一道题从输入到生成代码的主流程 |
| `sdc/retrieval.py` | 检索相关算法：BM25、向量检索、融合、重排 |
| `sdc/templates.py` | Jinja2 模板和 JSON 契约 |
| `sdc/evolve.py` | Prompt 进化与候选方案评估 |
| `sdc/bo.py` | 高斯过程（GP）贝叶斯优化 |
| `sdc/scoring.py` | 进化期间调用 Gurobi 并判断答案对错 |

---

## 2. 最小背景：什么是运筹优化与 Gurobi

### 2.1 运筹优化在做什么

运筹优化（Operations Research, OR）研究的是：在**目标**和**限制条件**同时存在时，怎样做出最优决策。

以生产问题为例：

- 决策：产品 A、B 各生产多少件，记为 \(x_A, x_B\)；
- 目标：最大化总利润；
- 约束：机器工时和原料不能超过可用量。

数学上可写为：

\[
\max \ 30x_A+50x_B
\]

\[
\text{s.t.}\quad
2x_A+4x_B\le100,\quad
x_A+3x_B\le90,\quad
x_A,x_B\ge0
\]

### 2.2 Gurobi 是什么

Gurobi 是求解优化问题的软件库。Python 代码不需要自己枚举所有 \(x_A,x_B\)，而是把目标和约束交给 Gurobi：

```python
import gurobipy as gp
from gurobipy import GRB

m = gp.Model()
x_a = m.addVar(lb=0, name="x_a")
x_b = m.addVar(lb=0, name="x_b")
m.setObjective(30 * x_a + 50 * x_b, GRB.MAXIMIZE)
m.addConstr(2 * x_a + 4 * x_b <= 100)
m.addConstr(x_a + 3 * x_b <= 90)
m.optimize()
print(m.ObjVal)
```

本项目的任务不是“让 LLM 算答案”，而是让 LLM 和模板合作生成这类模型。

---

## 3. 为什么不能直接让 LLM 读完整张 CSV

最直观的方案是把题面和 CSV 全部粘进 prompt，让 LLM 直接写代码。它的问题在数据变大时会迅速暴露：

1. **上下文有限**：几千行 CSV 可能根本放不下；
2. **复制错误**：模型可能漏行、改数字或把字符串当数值；
3. **不可审计**：代码里的数组从何而来难以核查；
4. **成本高**：每道题重复发送大量数字。

例如，正确的代码应在运行时读取真实数据：

```python
df = pd.read_csv("products.csv")
profit = df["Profit"].to_numpy()
```

而不是让 LLM 在代码中手抄：

```python
# 容易截断或抄错，不推荐
profit = [30, 50, 42, 17, ...]
```

这就是 SDC 的基本原则：**结构可以交给模型推理，数值必须回到原始 CSV。**

---

## 4. SDC：让 LLM 负责结构，让程序负责数值

### 4.1 Schema 是什么

Schema（模式）不是完整表，而是表的“说明书”：

```text
文件：products.csv
列：Product, Profit, MachineHours, Material
类型：object, float64, float64, float64
行数：2000
前 3 行：...
```

它让 LLM 能回答“`Profit` 是利润列吗？”而不必看到 2000 个具体利润数值。

项目入口：`pipeline.extract_schema()` 与 `schema_to_prompt()`。

### 4.2 Data Plan：把题意映射到列

Data Plan 是 LLM 输出的 JSON，回答“哪张表和哪几列分别是什么”：

```json
{
  "tables": [{"file_index": 0, "role": "products"}],
  "bindings": {
    "profit": {"file_index": 0, "column": "Profit"},
    "machine_use": {"file_index": 0, "column": "MachineHours"}
  },
  "row_filter": null
}
```

这比让模型随意写 Python 更安全：后续程序可以检查 JSON 是否完整、列名是否真的存在。

### 4.3 Model Spec：描述数学骨架

Model Spec 继续描述“要建什么模型”，例如最大化、变量类型、需要哪些约束；它不负责填入具体系数。随后模板将 Data Plan + Model Spec 转成可执行代码。

对应流程在 `pipeline.run_sdc_pipeline()`：

```text
Schema → 分类 → Data Plan → 校验 → Model Spec → 模板渲染
```

---

## 5. 检索增强生成 RAG：先找范例，再回答

### 5.1 RAG 是什么

RAG（Retrieval-Augmented Generation，检索增强生成）不是重新训练模型，而是在提问前先从一个“资料库”中找几条相关内容，连同问题一起交给 LLM。

类比开卷考试：

```text
没有 RAG：只靠记忆答题
有 RAG：先翻到两道相似例题，再答题
```

本项目把 **Train 集的题目及其结构范例**建成语料库；当处理 Val/Test 中的新题时，检索相似问题的 Data Plan 结构，帮助模型避免从零开始猜列绑定和约束角色。

### 5.2 RAG 在本项目中不检索什么

一个常见误解是“RAG 会从 CSV 中找几行数据”。本项目明确避免这样做：

- 检索对象：训练题的题面、题型、结构范例；
- 不检索对象：当前题 CSV 的具体数值行；
- 原因：抽到部分数据行不能代表完整约束，容易造成信息缺失。

### 5.3 一次检索如何进入 Prompt

```text
当前题：怎样从仓库向客户运输并最小化运费？
        ↓
检索到：两道运输问题的结构范例
        ↓
Prompt = 当前题 + 当前题 Schema + 范例 Data Plan
        ↓
LLM 生成当前题的 Data Plan
```

代码入口：`pipeline.build_corpus_from_rows()` 与 `retrieval.build_hybrid_retriever()`。

---

## 6. BM25：不依赖向量模型的关键词检索

### 6.1 BM25 要解决的问题

给定查询“warehouse customer transportation cost”，如何从一百道历史题中找到运输问题？最朴素的方法是数关键词重合，但会遇到两个问题：

- “cost” 到处出现，区分度很低；
- 一篇文档很长时，关键词多不一定更相关。

BM25 是经典的信息检索评分公式，用三个因素处理它们：

1. **词频**：词在某篇文档出现得多，通常更相关；
2. **逆文档频率（IDF）**：罕见词比常见词更有区分力；
3. **长度归一化**：避免长文档仅凭字多得分高。

### 6.2 IDF 的直觉

若“transportation”只出现在 3/100 道题中，它很有价值；若“maximize”出现在 80/100 道题中，它价值较低。BM25 用 IDF 表达这种差异：

\[
\mathrm{IDF}(t)=\log\left(1+\frac{N-\mathrm{df}(t)+0.5}{\mathrm{df}(t)+0.5}\right)
\]

其中 \(N\) 是文档数，\(\mathrm{df}(t)\) 是包含词 \(t\) 的文档数。

### 6.3 BM25 如何在项目里运行

`pipeline.BM25Index` 会：

1. 将文本分词（英文、数字、下划线和汉字）；
2. 为 Train 语料建立倒排统计和 IDF；
3. 用当前 Query 对每篇候选题打分；
4. 返回 `top_k` 条结构范例。

常用参数：

| 参数 | 初学者解释 |
|---|---|
| `top_k` | 最后交给 LLM 的范例数量 |
| `k1` | 词频增长多快趋于饱和 |
| `b` | 对长文本长度惩罚的程度 |
| `type_filter` | 只在同类题型中检索，减少不相干范例 |

BM25 的优点是无需额外模型或 API，且命中原因可解释；不足是难理解同义词，例如“depot”与“warehouse”未必直接匹配。

---

## 7. 混合检索：BM25、向量、RRF 与重排

BM25 只看词面。为补充它，本项目也提供向量检索和重排器，并可组合为混合检索（配置 `rag.mode`）。

### 7.1 向量检索：按语义找相似

Embedding（向量嵌入）会把一句文本编码成一串浮点数。语义相近的句子在向量空间中通常距离更近：

```text
"ship from depot to stores"  ──语义相近──  "transport warehouse goods to customers"
```

项目可用 `sentence-transformers` 编码文本、FAISS 查找近邻。它能补上词面不同但意思相近的情况。

### 7.2 为什么不直接选 BM25 或向量其中一个

两者擅长不同信号：

| 方法 | 擅长 | 可能失败 |
|---|---|---|
| BM25 | 精确列名、缩写、稀有专业词 | 同义词、改写表达 |
| 向量检索 | 意图与同义表达 | 专有 ID、精确术语 |

因此混合检索会先分别召回候选，再融合排序。

### 7.3 RRF：怎样融合两份排名

RRF（Reciprocal Rank Fusion，倒数排名融合）不直接比较 BM25 分数和向量相似度，因为两者量纲不同。它只看名次：

\[
\mathrm{RRF}(d)=\sum_{s\in\{\mathrm{BM25},\mathrm{embedding}\}}
\frac{1}{k+\mathrm{rank}_s(d)}
\]

同一文档若在两种检索中都排前面，累计分数会更高。`k` 是平滑常数，本项目由 `rrf_k` 配置。

### 7.4 重排：让更慢但更准的模型做最终裁判

Cross-encoder 重排器会把“查询 + 候选文档”一起送入模型，逐对判断相关性。它通常比独立编码的向量检索更精确，但更慢，所以只处理已经召回的少量候选。

在 `retrieval.py` 中，流程可概括为：

```text
BM25 召回 ─┐
           ├→ RRF 融合 → （可选）Cross-encoder 重排 → top_k
向量召回 ─┘
```

---

## 8. 把不可靠的文本变成可靠输入：JSON、校验与重试

LLM 输出经常有三类问题：多说解释文字、列名拼错、JSON 格式错误。SDC 不把这些输出直接执行，而是把它们当作待验证的数据。

### 8.1 JSON Schema 是什么

JSON Schema 相当于 JSON 的“类型定义”。例如要求 `bindings` 必须存在，且每个绑定都要有 `file_index` 和 `column`。

项目的 `DATA_PLAN_SCHEMA` 定义在 `templates.py`，`validate_json_schema()` 检查结构是否合格。

### 8.2 语义校验比格式校验更重要

即使 JSON 语法正确，下面的输出仍然有问题：

```json
{"bindings": {"profit": {"file_index": 0, "column": "Revenuee"}}}
```

`Revenuee` 不存在。`pipeline.verify_data_plan()` 会用真实 Schema 检查列名，并在有过滤条件时读取 CSV 确认过滤后不是空表。

### 8.3 失败后怎样处理

校验失败不会立刻结束：

```text
LLM 输出 → 校验失败
        → 把 “列 Revenuee 不存在” 放进下一轮提示
        → 再生成一次
```

达到重试上限仍失败时，状态是 `plan_invalid`。这比“悄悄猜一个列名继续运行”更诚实，也更便于统计失败原因。

---

## 9. Jinja2：为什么代码生成要用模板

### 9.1 模板和字符串拼接的区别

Jinja2 是 Python 常用模板引擎。它把**稳定的程序骨架**与**每题不同的参数**分开。

模板片段：

```jinja2
df = pd.read_csv(_p("{{ path }}"))
profit = df["{{ profit_column }}"].to_numpy()
```

渲染后：

```python
df = pd.read_csv(_p("products.csv"))
profit = df["Profit"].to_numpy()
```

### 9.2 为什么这适合优化建模

许多优化题的骨架高度重复：变量、目标、约束循环、`m.optimize()` 的写法相似；真正变化的是 CSV 路径、列名、过滤条件和少量题型结构。

模板的好处：

- 数字仍从 CSV 读取，不由 LLM 复制；
- Gurobi 的固定样板不用每题重写；
- 可以审查每一种题型生成什么代码；
- LLM 只要输出较小、较稳定的结构化 JSON。

`templates.render_code()` 会按题型选择 NRM、运输（TP）、分配（AP）、选址（FLP）等模板。

---

## 10. 自进化：GEPA 风格 Prompt 搜索

### 10.1 为什么要“进化” Prompt

Prompt 不只是几句说明，它会影响分类、列绑定和模型结构。手工调 Prompt 往往靠感觉；进化方法则把 Prompt 当作可以搜索的候选解。

注意：**Val 集**用于选择 Prompt，**Test 集**只留给最后报告。否则你会不断根据 Test 成绩改 Prompt，最终得到虚高结果。

### 10.2 GEPA 风格是什么意思

GEPA 是一类面向提示词的进化式搜索思想。一个“个体”包含：

```text
PromptIndividual =
  prompts：分类器、Planner、Modeler 等提示词
  rag_params：检索条数、BM25 参数、是否重排等
  fitness：在验证集上的成绩
```

本项目不是完整 DSPy GEPA：`mutate_prompt()` 从预设 hint 池挑选一条并追加到对应 prompt。它是轻量、可复现的“变异”，而不是另调一个 LLM 去反思并重写提示词。

### 10.3 如何选择父代

只比较平均分会丢掉“某些题型特别强”的候选。`coverage_pareto_select()` 使用 Pareto 支配：

- 若 A 在每题都不差于 B，且至少一题更好，则 A 支配 B；
- 从没有被其他候选支配的前沿中抽父代。

这保留了不同题型上的多样性。

### 10.4 Fitness 如何得到真实目标分

每个候选会在 Val（或先在小批量 Val）上跑完整流水线，并真正启动 Gurobi。目标分判定与正式评分相同：

\[
\frac{|\hat{y}-y|}{\max(1,|y|)}\le10^{-4}
\]

其中 \(\hat{y}\) 是生成代码求出的目标值，\(y\) 是数据集标准答案。默认 fitness 是：

\[
0.70\cdot\mathrm{objective\ accuracy}
+0.15\cdot\mathrm{classification\ accuracy}
+0.10\cdot\mathrm{plan\ valid\ rate}
+0.05\cdot\mathrm{cost\ term}
\]

实现位于 `evolve.evaluate_individual()`；真实求解封装在 `scoring.score_generated_code()`。`--dry-run` 不运行 Gurobi，也不会把“代码生成成功”冒充为目标正确。

---

## 11. 超参搜索：从 TPE 思想到 GP-EI 贝叶斯优化

### 11.1 先区分：什么是超参数

超参数不是模型从数据里自动学出的值，而是运行前由我们选择的配置。例如：

- `top_k`：给 LLM 几条检索范例；
- `bm25_k1`、`bm25_b`：BM25 的行为；
- `rrf_k`：融合排名时的平滑量；
- 是否启用重排器。

穷举所有组合很贵，因为每个组合都要跑 LLM 和 Gurobi。

### 11.2 TPE 是什么，为什么常被提起

TPE（Tree-structured Parzen Estimator）是常见的贝叶斯优化算法，Optuna 默认采样器就使用它。它把历史试验分成“表现好”和“表现差”两组，分别估计参数密度：

\[
l(x)=p(x\mid\mathrm{good}),\qquad g(x)=p(x\mid\mathrm{bad})
\]

再偏向选择 \(l(x)/g(x)\) 大的地方。直觉是：“哪些参数区域更像成功试验、又不像失败试验？”

### 11.3 本项目现在实际使用什么

本项目当前**不使用 TPE**，而是使用 GP-EI：

- **GP（Gaussian Process，高斯过程）**：用少量已试验的“参数 → fitness”观测，预测未试参数的平均表现与不确定性；
- **RBF 核**：认为参数相近的配置往往表现相近；
- **EI（Expected Improvement，期望提升）**：优先尝试既可能超过当前最佳、又仍不确定的地方。

RBF 核写作：

\[
k(x,x')=\sigma^2\exp\left(-\frac{\lVert x-x'\rVert^2}{2\ell^2}\right)
\]

\(\ell\)（lengthscale）越大，算法越相信“较远的参数也相似”；越小则更强调局部差异。

### 11.4 EI 如何平衡探索与利用

GP 给每个候选参数预测均值 \(\mu(x)\) 和标准差 \(\sigma(x)\)：

- 均值高：值得**利用**；
- 标准差高：值得**探索**，因为还不了解它；
- EI 把两者合成一个分数。

\[
\mathrm{EI}(x)=(\mu-f^\star-\xi)\Phi(z)+\sigma\phi(z)
\]

冷启动阶段没有足够历史试验，因此前 4 次随机采样；之后才拟合 GP 并最大化 EI。

代码入口：`bo.rbf_kernel()`、`bo.gp_posterior()`、`bo.expected_improvement()` 和 `bo.gp_ei_suggest()`。

---

## 12. 实验如何避免自欺欺人：切分、评分与报告

这一节只建立必要的实验概念；命令与文件清单请查 [`QUICKSTART.md`](../QUICKSTART.md) 和 [`GUIDE.md`](GUIDE.md)。

### 12.1 Train / Val / Test 分别干什么

| 集合 | 在本项目中的用途 | 能否参与最终 Test 成绩选择 |
|---|---|---|
| Train | 建立检索语料 | 否 |
| Val | 进化 Prompt、搜索超参数 | 否 |
| Test | 最终一次对外报告 | 不应反向参与选择 |

默认 `external_plus_lsor` 切分中，IndustryOR 100 题和 OR-Space Build 100 题全部进入 Train，作为检索语料；Val/Test 只包含 Large-Scale-OR 的 31/51 题。Large-Scale-OR 在数据目录粒度分组切分，因此同一个数据目录不会跨集合，避免模型通过相同 CSV 的不同题面“记住答案”。

### 12.2 什么算答对

评分器执行生成代码，读取 Gurobi 的 `ObjVal`，再与标准目标值比较相对误差。`correct_optimal=1` 表示目标值一致；它不自动保证每一条数学约束都在语义上正确。

正式命令 `score` 会使用独立子进程执行代码和墙钟超时，防止错误代码卡死主进程。随后 `report` 汇总各实验的准确率、题型拆分和检索指标。

---

## 13. 建议的源码阅读路线

按下面顺序，每次只跟一条数据流：

1. 运行 `python sdc/run.py dry-run --limit 1`，观察一题的日志；
2. 阅读 `pipeline.run_sdc_pipeline()`，对照第 4 节链路；
3. 阅读 `extract_schema()`、`plan_data()`、`verify_data_plan()`；
4. 在 `templates.py` 选一个 NRM 模板，理解 JSON 如何变成 Gurobi；
5. 阅读 `pipeline.BM25Index` 与 `retrieval.build_hybrid_retriever()`；
6. 最后阅读 `evolve.run_evolution()` 和 `bo.gp_ei_suggest()`。

---

## 14. 术语表与常见误解

| 术语 | 一句话解释 |
|---|---|
| Schema | CSV 的列名、类型、行数等结构摘要，不是整张表 |
| RAG | 先检索参考资料，再让 LLM 回答 |
| BM25 | 基于关键词频率、稀有度和文本长度的经典检索算法 |
| Embedding | 用向量表示文本语义 |
| RRF | 用“排名”而不是原始分数融合不同检索器 |
| Re-rank | 对少量候选逐对精排 |
| Jinja2 | 将固定代码骨架与题目参数组合成最终文本的模板引擎 |
| GEPA 风格 | 用候选、变异、验证分数来搜索 Prompt 的进化式方法 |
| TPE | 用好/坏试验的密度比做贝叶斯优化的方法；本项目当前未使用 |
| GP-EI | 用高斯过程预测表现，并用期望提升选择下一组超参 |

**常见误解**

1. “RAG 就是在当前 CSV 里抽几行。”不是；这里检索的是 Train 中的结构范例。
2. “LLM 直接得到最终数值答案。”不是；最终数值由 Gurobi 对完整 CSV 求解。
3. “进化在 Test 上挑最高分。”不是；选择只发生在 Val，Test 用于最终评估。
4. “`correct_optimal` 等于数学模型完全正确。”不一定；它只说明目标值在容差内匹配。
