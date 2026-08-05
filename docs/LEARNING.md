# SDC-OR 学习书

本书目标不是罗列仓库文件，而是讲清三件事：

1. **一条题从自然语言走到 Gurobi 目标值，中间每一步在干什么**；
2. **每一步为什么这样设计（原理）**；
3. **关键数据结构 / 算法 / 超参在实现里具体长什么样（技术细节 + 真实样例）**。

入口是 `python sdc/run.py`，默认配置在 `sdc/config.yaml`。下面所有例子都来自当前基准 `Test_Dataset/Large-scale-or/Large-scale-or-101.csv`。

---

## 0. 一句话问题定义

给定：自然语言优化题 + 若干 CSV + 最优目标值真值。  
希望：自动生成可执行的 Python/Gurobi 程序，且 `ObjVal` 与真值在容差内一致。

直接把整张 CSV 塞进 LLM 有三个问题：

| 问题 | 后果 |
|---|---|
| 上下文太长 | 大表放不进 prompt，或放进去也贵、慢 |
| 数值抄写不可靠 | LLM 容易改数字、漏行 |
| 难复现 | 同题多次运行输出漂移 |

SDC-OR 的核心分工：

```text
LLM 只做「结构」：题型、表角色、列绑定、约束配方
程序做「数值」：pandas 读完整 CSV → 渲染 Gurobi → 求解评分
```

因此流水线里出现的 `schema`、`data_plan`、`model_ir` 都不携带完整数值表；完整数字只在生成代码执行时读取。

---

## 1. 端到端主流程（先建立心智模型）

默认实验 `sdc_full`（分类 + Agentic 检索 + 分离 Planner/Modeler）大致是：

```text
Benchmark 一行
  │
  ├─① extract_schema        CSV → 列名/dtype/行数/前 3 行样本
  ├─② classify（可选）       Query (+ BM25 范例) → 题型标签
  ├─③ plan_draft            Query + Schema + 题型 → 草稿 data_plan（可错）
  ├─④ build_retrieval_query 草稿 → 结构化检索 query（无数值）
  ├─⑤ retrieve              Train 语料上 BM25 ⊕ 向量 → RRF → CrossEncoder
  ├─⑥ plan_refine           Query+Schema 权威 + 草稿 + 范例 → 最终 data_plan
  ├─⑦ modeler               data_plan → 闭集 model_ir（sense/变量/recipe）
  ├─⑧ render_ir_code        Jinja2 把 IR + bindings 渲染成 Gurobi Python
  └─⑨ score                 隔离子进程跑代码，比对 Label-objective
```

读后续章节时，始终对照这张图：每一节都是其中某个方框的放大。

---

## 2. 基准数据长什么样（真实字段）

主表 101 行。核心列：

| 列名 | 含义 |
|---|---|
| `Query` | 自然语言题面 |
| `Dataset_address` | 一个或多个 CSV 相对路径（换行分隔） |
| `Problem Type` | 基准题型标签 |
| `Label-objective` | 最优目标值真值（浮点/整数） |
| `Label-model` | 基准标注结构 JSON（含 `data_plan`、`model_spec`） |

题型分布（当前文件）：NRM 25、RA 22、Mixture 18、UFLP 14、TP 9、AP 5，其余为 `Others -...` 子类。

### 2.1 真实案例 A：运输问题 TP（多表）

```text
Problem Type: TP
Label-objective: 172752.8246

Dataset_address:
Test_Dataset/Large-scale-or/TP_testing/TP1/customer_demand.csv
Test_Dataset/Large-scale-or/TP_testing/TP1/supply_capacity.csv
Test_Dataset/Large-scale-or/TP_testing/TP1/transportation_costs.csv

Query（节选）:
Amazon operates multiple distribution centers ... daily demand ... in
"customer_demand.csv" ... supply capacity ... "supply_capacity.csv" ...
transportation cost ... "transportation_costs.csv" ... minimizing the
total transportation cost.
```

基准标注 `Label-model` 里的 `data_plan`（结构，不是数值）：

```json
{
  "problem_type": "TP",
  "tables": [
    {"file_index": 0, "role": "demand"},
    {"file_index": 1, "role": "supply"},
    {"file_index": 2, "role": "cost"}
  ],
  "bindings": {
    "demand_id": {"file_index": 0, "column": "customer"},
    "demand":    {"file_index": 0, "column": "demand"},
    "supply_id": {"file_index": 1, "column": "Unnamed: 0"},
    "supply":    {"file_index": 1, "column": "supply_capacity"},
    "cost":      {"file_index": 2, "column": "C1"}
  }
}
```

读法：

- `file_index` 对应 `Dataset_address` 解析后的第几个文件（从 0 起）；
- `role` 是语义角色（需求表 / 供给表 / 成本表）；
- `bindings` 把抽象量（demand、supply、cost）绑到真实列名。

基准标注里的 `model_spec` 仍可能用自然语言式 `expr`（人工标注习惯）。**运行时默认路径不会执行这些自由文本**，而是转成/生成闭集 `recipe`（见第 7 节）。

### 2.2 真实案例 B：收益管理 NRM（单表）

```text
Problem Type: NRM
Label-objective: 4003445.21
Dataset_address: Test_Dataset/Large-scale-or/NRM_testing/NRM1/MobileSalesDataset.csv
```

对应 CSV 真实表头与几行：

```csv
Product Name,Revenue,Demand,Initial Inventory
Adams Group_service,1003.56,10,80
Anderson-Leach_against,549.92,6,40
```

基准标注 bindings 会指向 `Revenue` / `Demand` / `Initial Inventory`。LLM 在 prompt 里只看到列名和 head(3)，不会看到全部 70+ 行；生成代码里才 `pd.read_csv(...)` 读全表。

### 2.3 真实案例 C：资源分配 RA（两表）

```text
Problem Type: RA
Label-objective: 150660
Dataset_address:
.../RA_testing/RA1/BakerySales1/capacity.csv
.../RA_testing/RA1/BakerySales1/products.csv
```

典型绑定：`profit←products.Value`，`resource_use←products.Weight`，`resource_limit←capacity.Capacity`。数学上就是加权背包式资源上界。

### 2.4 为什么切分要按「题型 + 数据目录」

同一物理 CSV 目录可能对应多道题面。若随机把它们分到 Train/Test，检索可能从「同数据不同题」泄漏结构。切分键是：

```text
normalize(Problem Type) + "::" + Dataset_address 第一条路径的父目录
```

例如 TP1 三表同属目录 `.../TP_testing/TP1/`，整组一起进 Train 或 Val 或 Test。  
职责分离：

| 集合 | 用途 |
|---|---|
| Train | 只建检索语料 |
| Val | 只做 prompt / RAG 超参选择（evolve） |
| Test | 只做最终泛化评测；禁止回头调参 |

当前比例约 60% / 10% / 30% → 约 train=55、val=11、test=35。

---

## 3. Schema：给 LLM 看什么、不看什么

`extract_schema()` 对每个 CSV 只提取：

```json
{
  "path": "Test_Dataset/.../customer_demand.csv",
  "columns": ["customer", "demand"],
  "dtypes": {"customer": "str", "demand": "int64"},
  "n_rows": 18,
  "sample": [
    {"customer": "C1", "demand": "4415"},
    {"customer": "C2", "demand": "5430"},
    {"customer": "C3", "demand": "81"}
  ],
  "error": null
}
```

**原理**：列名 + 少量样本足以做「列绑定」；行级数值留给求解器。  
编码：先 UTF-8，失败再 GBK。样本值截断到 80 字符。  
`schema_to_prompt()` 把上述结构格式化成：

```text
File 0: .../customer_demand.csv
  columns: ['customer', 'demand']
  dtypes: {...}
  n_rows: 18
  head(3): [...]
File 1: ...
```

这就是 Planner/Draft/Refine 输入里的 Schema 块。

---

## 4. 题型路由：标签如何影响后续路径

系统把基准标签归一化为少数族：`NRM / TP / RA / AP / FLP / Others`。  
例如 `UFLP` → 按 FLP 族处理；`Mixture`、`Others -Knapsack` → Others。

三种路由模式（实验开关）：

| 模式 | `predicted_type` 来源 | 在测什么 |
|---|---|---|
| `oracle_type` | 直接用主表 `Problem Type` | 分类完美时的上界 |
| `use_classification` | LLM 分类器输出 | 端到端真实路径 |
| `no_type_routing` | 强制 `Others` | 无题型路由时 SDC 能否硬扛 |

分类器 system prompt 要求**只输出一行标签**（NRM/RA/TP/...）。可选地先用 BM25 从 Train 取相似题面当 few-shot。  
失败且 `never_abort_stages=true` 时，会回退到 gold type 以便批处理继续——日志会标 `classification_fallback`，**不能把回退当成分类成功**。

题型决定两件事：默认 `model_ir` 骨架，以及检索时是否 `filter_by_type`（同题型语料优先）。

---

## 5. Data Plan：从题意到「列契约」

`data_plan` 是整条流水线的中枢契约。最小形状：

```json
{
  "problem_type": "NRM",
  "tables": [{"file_index": 0, "role": "products"}],
  "bindings": {
    "obj_coeff":    {"file_index": 0, "column": "Revenue"},
    "demand_ub":    {"file_index": 0, "column": "Demand"},
    "inventory_ub": {"file_index": 0, "column": "Initial Inventory"}
  },
  "row_filter": null
}
```

### 5.1 各字段在干什么

| 字段 | 原理 |
|---|---|
| `tables[].role` | 告诉下游「第 i 个文件扮演什么角色」，多表题必须对齐 |
| `bindings` | 抽象优化量 → `(file_index, column)`；后续 IR 只引用 binding 名，不写死列名 |
| `row_filter` | 可选行过滤（`contains` / `eq` / `ne` / `in`），对应题面里「只考虑某类产品」 |

### 5.2 验证器在检查什么

`verify_data_plan()` 不只做 JSON schema，还做语义检查：

1. `file_index` 指向可读文件；
2. binding 列名必须在该文件 schema 中存在；
3. `row_filter` 的列/算子合法，且过滤后非空；
4. TP/FLP 等题型要求关键角色与 binding 齐全。

失败信息会拼进下一次 Planner 的 feedback。`max_retries=2` ⇒ 最多 3 次尝试。

### 5.3 为什么允许启发式回退

`build_heuristic_plan()` / `build_fallback_plan()` 用文件名、列名关键词猜计划（如 NRM 找 Revenue/Demand/Inventory）。  
目的：`dry-run` 和 `never_abort` 时仍能产出可评分程序。日志里的 `plan_fallback` 标明这是系统兜底，不是模型真做对了。

---

## 6. Agentic RAG：检索的是「结构范例」，不是答案数值

### 6.1 为什么要 Generate-then-Retrieve

传统 `legacy_bm25` 用原题面 Query 检索。运筹题表面措辞差异大（Amazon vs Walmart），但**结构**可能相同（都是 demand/supply/cost 三表 TP）。

Agentic 模式先让 LLM 写一个**允许不完美**的草稿 plan，再把草稿压成结构查询去检索「长得像」的 Train 范例，最后 Refine。这是 Generate-then-Retrieve。

### 6.2 Draft 长什么样、检索 query 如何拼

Draft 与最终 plan 同 schema，还可带：

```json
"model_sketch": {
  "sense": "minimize",
  "variables": "x[i,j] continuous",
  "constraints_brief": ["demand_ge", "supply_le"]
}
```

`build_retrieval_query()` 拼出的字符串形如：

```text
Problem type: TP
Query: Amazon operates multiple distribution centers ...（截断到 query_char_limit，默认 300）
Bindings: demand:demand, supply:supply_capacity, cost:C1
Tables: demand, supply, cost
Constraints: demand_ge, supply_le
Sense: minimize
Variables: x[i,j] continuous
```

注意：这里仍然**没有**完整 CSV 数值。

### 6.3 语料文档怎么建

Train 每一行变成一篇检索文档（`corpus_text_from_row`）：

```text
Query + Problem Type + Dataset_address 前 200 字符 + Label-model 前 500 字符
```

metadata 另存 `instance_id`、`problem_type`、题面摘要、以及从 `Label-model` 抽出的 `data_plan_example`（给 Refine 看的结构范例）。

硬规则：

- 永远排除当前 `instance_id`（防自检索）；
- Val/Test **永不入语料**；
- 默认按题型过滤；`sdc_oracle` 关闭过滤以测「无题型路由」上界。

### 6.4 BM25：稀疏词频检索

实现是自研 `BM25Index`（无 Elasticsearch）。分词：英文/数字/下划线/中文：

```python
re.findall(r"[a-zA-Z0-9_\u4e00-\u9fff]+", text.lower())
```

打分（标准 BM25）：

```text
score(q,d) = Σ_t IDF(t) · f(t,d)·(k1+1) / [f(t,d) + k1·(1-b + b·|d|/avgdl)]
```

| 符号 | 含义 | 默认 |
|---|---|---|
| `k1` | 词频饱和：越大越重视重复出现 | 1.2 |
| `b` | 文档长度归一：越大越惩罚长文档 | 0.75 |
| `IDF` | 稀有词权重大 | 由语料 df 估计 |

**原理**：BM25 擅长关键词重合（列名、`transportation`、`demand`）。对同义改写较弱，所以后面要接向量检索。

### 6.5 向量检索与 IndexFlatIP

Embedding 模型：`sentence-transformers/all-MiniLM-L6-v2`。  
编码时 `normalize_embeddings=True`，即每个向量做 **L2 归一化**：‖v‖₂ = 1。

对已归一化向量：

```text
余弦相似度 cos(q, d) = q·d / (‖q‖‖d‖) = q·d
```

因此「最大内积」≡「最大余弦」。FAISS 的：

```text
IndexFlatIP(dim)
```

含义拆开讲：

| 片段 | 意思 |
|---|---|
| `Index` | FAISS 索引对象 |
| `Flat` | 暴力精确搜索，不建 IVF/HNSW 近似结构；语料只有几十篇 Train，精确即可 |
| `IP` | Inner Product，按内积最大返回邻居 |

流程：

1. 把全部 Train 向量 `index.add(vectors)`；
2. 查询时编码 query → `index.search(q, fetch)` 得到 `(scores, idxs)`；
3. 再按题型过滤、排除当前 id，取前 `recall_k`。

若 FAISS 不可用：直接 `scores = corpus_matrix @ q`（矩阵乘），再排序——数学等价，只是没有 C++ 加速。  
向量按「语料内容 hash + 模型名」缓存到 `.cache/sdc-or/`，避免每次重算。

### 6.6 RRF：如何融合两套排序

BM25 分数与余弦分数量纲不同，不能直接相加。**Reciprocal Rank Fusion** 只看名次：

```text
RRF(d) = Σ_{source ∈ {bm25, emb}}  1 / (rrf_k + rank_source(d))
```

- `rank` 从 1 开始；
- `rrf_k` 默认 60：平滑常数，避免 rank=1 过度主导；
- 某文档只出现在一个列表里，仍可得分。

例：文档 A 在 BM25 第 1、向量第 5；B 在 BM25 第 3、向量第 2（`rrf_k=60`）：

```text
RRF(A) = 1/61 + 1/65 ≈ 0.0318
RRF(B) = 1/63 + 1/62 ≈ 0.0320  → B 略胜
```

### 6.7 CrossEncoder 重排

`agentic_hybrid_rerank` 在 RRF 候选（最多 `recall_k`）上再跑 `cross-encoder/ms-marco-MiniLM-L-6-v2`。

与 bi-encoder（先各自编码再点积）不同，**CrossEncoder 把 (query, doc) 拼成一对送进 Transformer**，直接输出相关性标量。更准、更贵，所以只对短名单重排。

每个候选被拼成短文档：

```text
problem_type + query前200字 + data_plan_example JSON 前300字
```

取最终 `top_k`（默认 2）交给 Refine。

### 6.8 四种 RAG mode 对照

| mode | 查询从哪来 | 排序栈 |
|---|---|---|
| `legacy_bm25` | 原题面 | BM25 |
| `agentic_bm25` | Draft 结构 query | BM25 |
| `agentic_hybrid` | Draft 结构 query | BM25 + Emb + RRF |
| `agentic_hybrid_rerank` | Draft 结构 query | Hybrid + CrossEncoder |

任何阶段失败都会降级（无向量→只用 BM25；无重排→保留 RRF 顺序），并写入 `retrieval_degradations`。

### 6.9 Refine：范例是顾问，不是老师

Refine 的 prompt 明确：

- **Query + Schema 权威**；
- Draft 可能错；
- 检索到的例子只是结构参考——**禁止抄当前 schema 不存在的列名**。

通过验证的 plan 才进入 Modeler。

---

## 7. model_ir：闭集约束配方如何变成 Gurobi

### 7.1 为什么不用自由文本约束

若允许 LLM 输出任意 `expr` 或任意 Python，会有：

- 注入风险（任意代码）；
- 不可验证（列是否存在、公式是否合法）；
- 难消融（不知道错在绑定还是约束）。

因此生产路径要求 `model_ir.constraints[].recipe` ∈ 闭集：

| recipe | 数学含义 | 典型题型 |
|---|---|---|
| `per_index_ub` | `x[i] ≤ u[i]` | NRM inventory/demand |
| `weighted_sum_le` | `Σ w[i]x[i] ≤ L` | RA / 多资源产能 |
| `weighted_sum_ge` | `Σ w[i]x[i] ≥ L` | 营养/需求下界 |
| `sum_le` | `Σ x[i] ≤ L` | 总量上界 |
| `sum_eq` / `cardinality_eq` | `Σ x[i] = k` | 恰选 k |
| `shift_cover_ge` | 班次覆盖需求 | Others 排班 |
| `transport_demand_ge` | `Σᵢ x[i,j] ≥ d[j]` | TP |
| `transport_supply_le` | `Σⱼ x[i,j] ≤ s[i]` | TP |
| `assign_row_le` | `Σⱼ x[i,j] ≤ 1` | AP |
| `assign_col_eq` | `Σᵢ x[i,j] = 1` | AP |
| `facility_demand_ge` | `Σᵢ x[i,j] ≥ d[j]` | FLP |
| `facility_link` | `x[i,j] ≤ d[j]·y[i]` | FLP |

执行契约：`variables[].vtype` 必须为 `CONTINUOUS` / `INTEGER` / `BINARY`（渲染前会规范化大小写与别名）。Modeler 在 schema/IR 校验失败时会把错误反馈进 prompt 并重试（`codegen.modeler_retries`，默认 2）；用尽后才规则兜底。

### 7.2 NRM 默认 IR 示例

```json
{
  "sense": "maximize",
  "variables": [{"name": "x", "vtype": "INTEGER", "lb": 0}],
  "objective": {"coeff_binding": "obj_coeff"},
  "constraints": [
    {"recipe": "per_index_ub", "ub_binding": "inventory_ub"},
    {"recipe": "per_index_ub", "ub_binding": "demand_ub"}
  ]
}
```

渲染时：从 `data_plan.bindings["obj_coeff"]` 找到 `Revenue` 列，读 CSV，构造 `m.setObjective(...)`；两个 `per_index_ub` 分别变成库存上界与需求上界约束。  
`verify_model_ir()` 检查 sense、变量非空、recipe 名合法、以及所有 `*_binding` 都能在 plan 里解析。

### 7.3 基准标注 `expr` 与运行时 `recipe` 的关系

基准 `Label-model.model_spec` 常写：

```json
{"expr": "x[i] <= inventory_ub[i]"}
```

`normalize_model_ir()` 会把可识别模式映射成 recipe；映射不了的自由文本**不会被执行**。标准题族若 IR 无效，回退到该族 `default_model_ir()`——这是 fail-closed。

### 7.4 Others 的「尽力编译」

Others 没有稳定模板。系统根据已有 binding 拼约束：有 `capacity`/`demand_ub` → `per_index_ub`；有 `weight`+`limit` → `weighted_sum_le`。  
这覆盖不了任意 OR 问题（例如真实 workforce scheduling 的滚动班次覆盖），所以 Others 准确率通常更低——这是能力边界，不是 bug 隐瞒。

---

## 8. 评分：什么叫「做对了」

隔离子进程执行生成代码，解析 `Optimal objective: {ObjVal}`，与真值比较：

```text
|ObjVal - Label-objective|  ≤  tolerance × max(1, |Label-objective|)
```

默认 `tolerance = 1e-4`。  
例：真值 `172752.8246`，允许绝对误差约 `17.27`。

**重要局限**：目标值吻合 ≠ 约束语义完全正确。不同可行域可能偶然得到相同最优值。分析错误时要同时看 `verifier_errors`、`ir_errors`、生成代码与 `stage_fallbacks`。

---

## 9. 实验矩阵：每条实验在隔离什么变量

不必背文件名；理解「关掉/打开哪一层」即可：

| 实验 | 分类 | 题型 | RAG | Plan/IR |
|---|---|---|---|---|
| `bare_codegen` | 无 | — | 无 | LLM 直接写完整 Python |
| `sdc_oracle` | 无 | 强制 Others | 全 Train | 分离 |
| `sdc_full` | 有 | 预测 | 按型 | 分离（全流程） |
| `sdc_full_joint` | 有 | 预测 | 按型 | 一次联合输出 plan+IR |
| `sdc_evolved` | 有 | 预测 | **加载 evolve 产物** | 分离 |

推荐完整评测：

```bash
for exp in bare_codegen sdc_oracle sdc_full sdc_full_joint; do
  python sdc/run.py run --experiment "$exp" --split test --workers 8
done
python sdc/run.py evolve --workers 8
python sdc/run.py run --experiment sdc_evolved --split test --workers 8
python sdc/run.py score --workers 8
python sdc/run.py report
```

---

## 10. Evolve：hint 到底是什么、怎么写进 prompt

Evolve **从不碰 Test**。它只用 Train 建语料、在 Val 上选配置，产物给 `sdc_evolved`。

### 10.1 两阶段搜索

```text
① Prompt 阶段（最多 max_children=12）
   baseline → 反复：选父代 → 选模块 → 追加一条 hint → 在 Val 上评测
   → 按 Obj* 取当前优胜者

② RAG 阶段（最多 max_bo_trials=30）
   固定优胜者的 prompts
   → GP-EI 提议一组 RAG 超参 → 再在 Val 上完整评测
   → 仅当 Obj* 严格更好才替换 winner

③ 写出 best_prompts.json（prompts + rag_params）
```

### 10.2 个体怎么评：四个 0/1 → 题型几何平均

对 Val 每一题跑完整 SDC，再打四个二值分：

| 指标 | =1 的条件 |
|---|---|
| `cls` | 预测题型（归一化后）= gold |
| `plan` | data_plan 验证通过且非 invalid |
| `ir` | model_ir 验证通过 |
| `obj` | Gurobi 目标值过容差 |

先按题型算平均率（如 NRM 的 obj 正确率），再对各题型的率做**平滑几何平均**：

```text
star = exp( mean( log(max(rate,0) + ε) ) ) - ε ,   ε=1e-6
```

为什么用几何平均而不是算术平均？  
几何平均对「某一题型崩盘」更敏感：若 FLP 的 obj 率接近 0，Obj* 会被拉得很低，避免「多数简单题型刷高平均、困难题型被掩盖」。  
业务 fitness 固定为 **Obj***；Cls*/Plan*/Ir* 用于诊断与选择，不直接当最终 fitness。

### 10.3 父代选择：三维 Pareto，不是只看 Obj*

候选目标向量 `(Cls*, Plan*, Obj*)`。  
个体 A **支配** B：三维都不差，且至少一维更好。  
父代从**非支配前沿**均匀随机抽——保留「分类很强但目标一般」等多样性，避免过早收敛到单一 Obj* 尖峰。

### 10.4 改哪个模块：bottleneck_sample

默认不是均匀乱改，而是给短板更高权重：

```text
P(改 classifier)          ∝ max(0.05, 1 - Cls*)
P(改 planner/draft/refine) ∝ max(0.05, 1 - Plan*)
P(改 modeler)             ∝ max(0.05, 1 - Obj*)
```

Draft/Refine 模块仅在 `agentic_*` RAG mode 下可选（非 agentic 没有这两段 prompt）。

### 10.5 Hint 库：真实写法与追加方式

Hint **不是**让另一个 LLM 重写整段 prompt。库在 `sdc/evolution_hints.yaml`，每条形如：

```yaml
- id: planner.columns_exist_v1
  module: data_planner          # 接到哪段 system prompt
  text: |
    Double-check column names against schema before answering; never invent columns.
  tags: [schema, verifier]
  compatible_modes: [legacy_bm25, agentic_bm25, agentic_hybrid, agentic_hybrid_rerank]
```

更多真实例子：

| id | 追加到 | 文本在说什么 |
|---|---|---|
| `classifier.no_explanation_v1` | classifier | 只回一行类型，不要解释 |
| `classifier.tp_keywords_v1` | classifier | 同时出现 supply/demand/transport cost → 标 TP |
| `draft.retrieval_oriented_v1` | data_planner_draft | 草稿为检索服务，不追求最终正确 |
| `refine.fix_verifier_v1` | data_planner_refine | 优先修上次 verifier 报错 |
| `modeler.recipes_only_v1` | modeler | 只能选闭集 recipe，禁止自由 expr |
| `modeler.nrm_dual_ub_v1` | modeler | NRM 必须有 inventory 与 demand 两个 `per_index_ub` |

变异函数字面意思就是**字符串追加**：

```python
def mutate_prompt_with_hint(text, hint):
    addition = hint["text"].strip()
    if addition in text:
        return text
    return text.rstrip() + "\n" + addition
```

**具体前后对比**（classifier 基线 + 一条 hint）：

基线 prompt（节选）：

```text
You classify operations-research benchmark instances.
...
Reply with a single line: the exact type string, no explanation.
```

若抽中 `classifier.tp_keywords_v1`，子代变成：

```text
You classify operations-research benchmark instances.
...
Reply with a single line: the exact type string, no explanation.
If the query mentions supply capacity, customer demand, and transportation cost together, label TP.
```

规则：

- 一次变异只追加**一条**尚未用过的 hint（`used_hint_ids` 去重）；
- hint 必须 `compatible_modes` 包含当前 RAG mode；
- 不删除、不改写原文——保证可归因：child 相对 parent 的唯一文本差就是那一行。

每个 child 记录：`parent_version`、`hint_id`、`mutated_module`、各项 star、相对 parent 的 Δ，以及该模块主指标的 `delta_primary`（classifier→Cls*，planner*→Plan*，modeler→Obj*）。这就是 attribution。

### 10.6 第二阶段：RBF 高斯过程 + Expected Improvement

Prompt 定住后，只搜 RAG 超参。搜索空间包括：

| 参数 | 范围 | 直觉 |
|---|---|---|
| `top_k` | 1–5 | 最终给 Refine 几个范例 |
| `recall_k` | 10/15/20/30 | 召回短名单长度 |
| `rrf_k` | 30/60/90 | RRF 平滑 |
| `bm25_k1` / `bm25_b` | 连续 | BM25 词频/长度行为 |
| `mode` | 四种 RAG | 整条检索栈 |
| `query_char_limit` | 150/300/450 | Draft query 里题面截断 |
| `rerank.enabled` | bool | 是否 CrossEncoder |
| `planner_retries` | 1–3 | Refine 重试次数 |

离散/连续维先映射到单位超立方体 `[0,1]^d`。用**零均值 GP + RBF 核**：

```text
k(x,x') = σ² exp( -‖x-x'‖² / (2ℓ²) )
```

默认 `ℓ=0.35`，`σ²=1`，观测噪声 `1e-4`。  
后验均值 μ、标准差 σ 用 Cholesky 解线性系；失败则伪逆。

采集函数 **Expected Improvement**（最大化）：

```text
z  = (μ - best - ξ) / σ
EI = (μ - best - ξ) Φ(z) + σ φ(z)
```

- `best`：目前最好的 Obj*；
- `ξ=0.01`：要求「值得一点提升」才探索；
- `Φ/φ`：标准正态 CDF/PDF。

前 4 次 trial 随机（并偏向当前 base mode）；之后在 64 个随机候选 + 最优点附近抖动点上最大化 EI。  
每次 trial 都要在**完整 Val** 上重跑——贵，但避免用代理指标选参。只有 Obj* **严格更大**才换 winner。

---

## 11. 把整条链路串成一个具体走位（TP 题）

以第 2.1 节 Amazon TP 为例，默认 `sdc_full` + `agentic_hybrid_rerank`：

1. **Schema**：三文件 → File0 demand 列 `customer,demand`；File1 supply；File2 宽表矩阵列 `C1..C18`。
2. **分类**：LLM（可加 BM25 范例）应输出 `TP`。
3. **Draft**：可能产出接近基准标注的 tables/bindings，哪怕 cost 列绑错也没关系——它主要用于检索。
4. **检索 query**：`Problem type: TP` + Bindings/Tables/Constraints...
5. **检索**：在 Train 的其他 TP 上 BM25+向量 → RRF → 重排，拿到 2 个 `data_plan_example`。
6. **Refine**：以本题目 Schema 为准修正列名（注意 supply 表常见 `Unnamed: 0` 这种 pandas 读入的无名索引列）。
7. **Modeler**：`sense=minimize`，变量 `x[i,j]` CONTINUOUS，`transport_demand_ge` + `transport_supply_le`。
8. **渲染/求解**：代码 `read_csv` 三表，建模型，打印 ObjVal；与 `172752.8246` 比容差。

若某步失败：验证反馈重试 → 题族默认 IR → 最终 stub；全程在 `instances.jsonl` 留痕。

---

## 12. 设计原则（读完后应能复述）

1. **结构与数值分离**：LLM 从不可靠地抄大表；程序读 CSV。
2. **契约可验证**：plan/IR 先过 verifier，再 codegen。
3. **约束闭集**：recipe 可枚举、可测试、可 fail-closed。
4. **检索结构而非措辞**：Agentic draft 把「长得像的模型」找出来。
5. **混合检索**：稀疏（BM25）抓关键词，稠密（MiniLM+IP）抓同义，RRF 融秩，CrossEncoder 精排。
6. **进化不碰 Test**：Val 上选 prompt/超参；hint 追加式可归因；RAG 用 GP-EI 省试验次数。
7. **可观测回退**：`never_abort` 保证批跑，但 fallback ≠ 模型成功。

---

## 13. 动手最小路径

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk-...
python -m pytest sdc/tests -q
python sdc/run.py dry-run --limit 3          # mock LLM，看流水线产物
python sdc/run.py run --experiment sdc_full --split test --limit 2
python sdc/run.py score
# 进化（只动 Val）
python sdc/run.py evolve --workers 4
python sdc/run.py run --experiment sdc_evolved --split test
```

读日志时优先看：`predicted_type`、`verifier_errors`、`ir_errors`、`retrieval_degradations`、`stage_fallbacks`、`scored.csv` 的 ObjVal——用它们区分「模型做对了」「校验过了」「系统兜底继续跑」。

---

## 14. 常见概念速查

| 术语 | 一句话 |
|---|---|
| Schema | CSV 的列/类型/行数/head(3)，进 prompt |
| data_plan | 表角色 + 列绑定契约 |
| model_ir | sense/变量/闭集 recipe，可渲染 |
| recipe | 预定义约束模板名，不是自由公式 |
| BM25 | 词频型稀疏检索 |
| L2 归一化 + IndexFlatIP | 用精确内积做余弦近邻 |
| RRF | 按名次融合多路检索 |
| CrossEncoder | (q,d) 联合打分重排 |
| Obj* | 各题型目标正确率的几何平均 |
| hint | 追加到某模块 system prompt 的一行指令 |
| GP-EI | 用高斯过程代理 Obj*，选期望提升最大的超参 |
