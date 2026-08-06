"""Offline unit tests for SDC-OR (no API required for most cases)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "vendor"))

from sdc.pipeline import (  # noqa: E402
    CallRecord,
    LLMRunner,
    apply_row_filter,
    build_fallback_plan,
    extract_schema,
    run_sdc_pipeline,
    verify_data_plan,
)
from sdc.templates import (  # noqa: E402
    DATA_PLAN_SCHEMA,
    default_model_spec,
    example_data_plan,
    normalize_problem_type,
    render_code,
    validate_json_schema,
)


def test_normalize_problem_type():
    assert normalize_problem_type("TP") == "TP"
    assert normalize_problem_type("Others -Knapsack") == "Others"
    assert normalize_problem_type("NRM") == "NRM"
    assert normalize_problem_type("UFLP") == "FLP"


def test_extract_schema_nrm():
    df_path = REPO / "Test_Dataset/Large-scale-or/NRM_testing/NRM6/RestaurantSalesreport.csv"
    if not df_path.is_file():
        return
    rel = "Test_Dataset/Large-scale-or/NRM_testing/NRM6/RestaurantSalesreport.csv"
    schema = extract_schema(rel, REPO)
    assert schema["files"]
    assert schema["files"][0]["columns"]


def test_data_plan_schema_validation():
    for family in ("NRM", "TP", "RA", "AP", "FLP", "UFLP", "Others", "Mixture"):
        plan = example_data_plan(family)
        errs = validate_json_schema(plan, DATA_PLAN_SCHEMA)
        assert not errs, f"{family}: {errs}"
        assert plan["problem_type"] in {"NRM", "TP", "RA", "AP", "FLP", "Others"}


def test_example_data_plan_matches_train_typical_columns():
    """Static few-shots use columns that exist on the Train-typical CSV files."""
    cases = {
        "NRM": (
            ["Test_Dataset/Large-scale-or/NRM_testing/NRM1/MobileSalesDataset.csv"],
            ["Revenue", "Demand", "Initial Inventory"],
        ),
        "RA": (
            [
                "Test_Dataset/Large-scale-or/RA_testing/RA1/BakerySales1/capacity.csv",
                "Test_Dataset/Large-scale-or/RA_testing/RA1/BakerySales1/products.csv",
            ],
            ["Capacity", "Value", "Weight"],
        ),
        "AP": (
            ["Test_Dataset/Large-scale-or/AP_testing/AP2/manager_project_costs.csv"],
            [],  # cost_matrix; first col may be Unnamed: 0
        ),
        "FLP": (
            [
                "Test_Dataset/Large-scale-or/UFLP_testing/UFLP1/demand.csv",
                "Test_Dataset/Large-scale-or/UFLP_testing/UFLP1/fixed_cost.csv",
                "Test_Dataset/Large-scale-or/UFLP_testing/UFLP1/transportation_costs.csv",
            ],
            ["customer", "demand", "fixed_costs"],
        ),
    }
    for family, (paths, must_have) in cases.items():
        addr = "\n".join(paths)
        if not all((REPO / p).is_file() for p in paths):
            continue
        schema = extract_schema(addr, REPO)
        all_cols = {c for f in schema["files"] for c in f.get("columns", [])}
        plan = example_data_plan(family)
        for col in must_have:
            assert col in all_cols, f"{family}: expected column {col} in {all_cols}"
        for bind in plan["bindings"].values():
            fi = bind["file_index"]
            col = bind["column"]
            assert col in schema["files"][fi]["columns"], (
                f"{family}: binding {col} not in file {fi} cols {schema['files'][fi]['columns']}"
            )


def test_row_filter_contains():
    df = pd.DataFrame({"Category": ["Baby", "Other", "Baby2"], "v": [1, 2, 3]})
    sub = apply_row_filter(df, {"column": "Category", "op": "contains", "value": "Baby"})
    assert len(sub) == 2


def test_normalize_ingest_output_repairs_common_llm_mistakes():
    from sdc.ir_codegen import verify_model_ir
    from sdc.pipeline import normalize_ingest_output

    blob = {
        "data_plan": {
            "tables": [{"file_index": 0, "role": "main"}],
            "bindings": {
                "profit": {"file_index": 0, "column": "profit"},
                "resource_use": {"file_index": 0, "column": "usage"},
                "resource_limit": {"file_index": 0, "column": "cap"},
            },
            "row_filter": "Baby Food",
        },
        "model_ir": {
            "sense": "max",
            "variables": [{"name": "x", "vtype": "CONTINUOUS", "lb": 0}],
            "objective": {"coeff_binding": "profit"},
            "constraints": [
                {
                    "recipe": "weighted_sum_le",
                    "weight_binding": {"file_index": 0, "column": "usage"},
                    "limit_binding": "resource_limit",
                }
            ],
        },
    }
    fixed = normalize_ingest_output(blob)
    assert fixed["data_plan"]["row_filter"] is None
    assert fixed["model_ir"]["sense"] == "maximize"
    assert fixed["model_ir"]["constraints"][0]["weight_binding"] == "resource_use"
    ok, errs = verify_model_ir(fixed["data_plan"], fixed["model_ir"])
    assert ok, errs


def test_verify_model_ir_dict_binding_ref_is_fail_not_crash():
    from sdc.ir_codegen import verify_model_ir

    plan = {
        "tables": [{"file_index": 0, "role": "main"}],
        "bindings": {"w": {"file_index": 0, "column": "c"}},
    }
    ir = {
        "sense": "minimize",
        "variables": [{"name": "x", "vtype": "CONTINUOUS"}],
        "objective": {"coeff_binding": "w"},
        "constraints": [{"recipe": "weighted_sum_le", "weight_binding": {"file_index": 0, "column": "c"}}],
    }
    ok, errs = verify_model_ir(plan, ir)
    assert not ok
    assert any("must be a binding name string" in e for e in errs)


def test_verify_data_plan_nrm():
    csv_rel = "Test_Dataset/Large-scale-or/NRM_testing/NRM6/RestaurantSalesreport.csv"
    if not (REPO / csv_rel).is_file():
        return
    schema = extract_schema(csv_rel, REPO)
    assert schema["files"][0]["columns"]


def test_render_nrm_template():
    csv_rel = "Test_Dataset/Large-scale-or/NRM_testing/NRM6/RestaurantSalesreport.csv"
    if not (REPO / csv_rel).is_file():
        return
    schema = extract_schema(csv_rel, REPO)
    cols = schema["files"][0]["columns"]
    rev = "Revenue" if "Revenue" in cols else cols[-1]
    dem = "Demand" if "Demand" in cols else cols[0]
    inv = "Initial Inventory" if "Initial Inventory" in cols else cols[0]
    plan = {
        "problem_type": "NRM",
        "tables": [{"file_index": 0, "role": "products"}],
        "bindings": {
            "obj_coeff": {"file_index": 0, "column": rev},
            "demand_ub": {"file_index": 0, "column": dem},
            "inventory_ub": {"file_index": 0, "column": inv},
        },
    }
    spec = default_model_spec("NRM")
    code = render_code("NRM", schema, plan, spec, str(REPO).replace("\\", "/"))
    assert "gurobipy" in code
    assert "read_csv" in code


def test_others_render_and_fallback_plan():
    cases = [
        "Test_Dataset/Large-scale-or/Others_example/Others2/44.csv",
        "Test_Dataset/Large-scale-or/Others_example/Others3/value.csv",
    ]
    for rel in cases:
        if not (REPO / rel).is_file():
            continue
        schema = extract_schema(rel, REPO)
        plan = build_fallback_plan(schema, "Others")
        ok, errors = verify_data_plan(schema, plan)
        assert ok, errors
        code = render_code("Others", schema, plan, default_model_spec("Others"), str(REPO))
        assert "gurobipy" in code
        assert "read_csv" in code


def test_pipeline_never_aborts_on_bad_llm_plan():
    class BadPlanRunner(LLMRunner):
        def invoke(self, role, system, user, stage=""):
            record = CallRecord(stage=stage or role, role=role, latency_s=0.0)
            if role == "data_planner":
                return json.dumps({
                    "problem_type": "Others",
                    "tables": [{"file_index": 0, "role": "main"}],
                    "bindings": {"obj_coeff": {"file_index": 0, "column": "does_not_exist"}},
                }), record
            return json.dumps(default_model_spec("Others")), record

    rel = "Test_Dataset/Large-scale-or/Others_example/Others3/value.csv"
    if not (REPO / rel).is_file():
        return
    result = run_sdc_pipeline(
        {
            "instance_id": 76,
            "Query": "Select items to maximize their value under a weight limit.",
            "Problem Type": "Others -Knapsack",
            "Dataset_address": rel,
        },
        BadPlanRunner(),
        use_classification=False,
        use_rag=False,
        never_abort=True,
        repo_root=REPO,
        rag_mode="legacy_bm25",
    )
    assert result.status == "ok"
    assert result.code
    assert result.plan_invalid
    assert result.extra["plan_fallback"] is True
    assert "plan_fallback" in result.extra["stage_fallbacks"]


def test_build_retrieval_query_no_numeric_leak():
    from sdc.pipeline import build_retrieval_fields, build_retrieval_query

    draft = {
        "tables": [{"file_index": 0, "role": "main"}],
        "bindings": {
            "obj_coeff": {"file_index": 0, "column": "value"},
            "weight": {"file_index": 0, "column": "weight"},
        },
        "model_sketch": {
            "sense": "maximize",
            "variables": "x[i]",
            "constraints_brief": ["knapsack", "capacity"],
        },
    }
    q = "Maximize total value under weight 15 using items from CSV with many numbers 1.23 4.56"
    fields = build_retrieval_fields(draft, q, query_char_limit=80)
    assert "obj_coeff:value" in fields["bindings"]
    assert "knapsack" in fields["constraints"]
    text = build_retrieval_query(q, draft, query_char_limit=80)
    assert "Bindings:" in text
    assert "[[1,2,3]]" not in text


def test_rrf_fusion_and_dedup():
    from sdc.retrieval import RetrievalHit, reciprocal_rank_fusion

    a = [
        RetrievalHit(1.0, {"instance_id": 1, "problem_type": "TP"}, "bm25"),
        RetrievalHit(0.5, {"instance_id": 2, "problem_type": "TP"}, "bm25"),
    ]
    b = [
        RetrievalHit(0.9, {"instance_id": 2, "problem_type": "TP"}, "emb"),
        RetrievalHit(0.8, {"instance_id": 3, "problem_type": "NRM"}, "emb"),
    ]
    fused = reciprocal_rank_fusion([a, b], k=60)
    ids = [h.meta["instance_id"] for h in fused]
    assert len(ids) == len(set(ids))
    assert ids[0] in (1, 2)


def test_hybrid_degrades_without_embedding_model(tmp_path):
    from sdc.retrieval import build_hybrid_retriever

    rows = [
        {
            "instance_id": 0,
            "Query": "transport goods from warehouses",
            "Problem Type": "TP",
            "Dataset_address": "a.csv",
            "Label-model": "min cost flow",
        },
        {
            "instance_id": 1,
            "Query": "allocate inventory by revenue",
            "Problem Type": "NRM",
            "Dataset_address": "b.csv",
            "Label-model": "max revenue",
        },
    ]

    def boom_encode(texts):
        raise RuntimeError("no model")

    rag_cfg = {
        "mode": "agentic_multifield_rerank",
        "top_k": 1,
        "recall_k": 5,
        "rrf_k": 60,
        "filter_by_type": False,
        "embedding": {"cache_dir": str(tmp_path / "cache")},
        "rerank": {"enabled": True},
    }
    retriever = build_hybrid_retriever(
        rows, rag_cfg, encode_fn=boom_encode, repo_root=REPO
    )
    assert retriever.multifield is not None
    assert retriever.multifield.available is False
    ret = retriever.retrieve({"query": "transport", "bindings": "", "constraints": ""}, exclude_id=99)
    assert ret.hits
    assert ret.hits_bm25


def test_hybrid_with_fake_embedding_and_rerank(tmp_path):
    import numpy as np
    from sdc.retrieval import build_hybrid_retriever

    rows = [
        {
            "instance_id": i,
            "Query": q,
            "Problem Type": pt,
            "Dataset_address": f"{i}.csv",
            "Label-model": pt,
        }
        for i, (q, pt) in enumerate(
            [
                ("transport supply demand cost", "TP"),
                ("maximize revenue inventory demand", "NRM"),
                ("assign managers to projects", "AP"),
            ]
        )
    ]

    def fake_encode(texts):
        dim = 16
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                out[i, ord(ch) % dim] += 1.0
            n = np.linalg.norm(out[i]) or 1.0
            out[i] /= n
        return out

    def fake_rerank(query, docs):
        qset = set(query.lower().split())
        return [float(len(qset & set(d.lower().split()))) for d in docs]

    rag_cfg = {
        "mode": "agentic_multifield_rerank",
        "top_k": 2,
        "recall_k": 3,
        "rrf_k": 60,
        "filter_by_type": False,
        "embedding": {"cache_dir": str(tmp_path / "cache2")},
        "rerank": {"enabled": True},
    }
    retriever = build_hybrid_retriever(
        rows,
        rag_cfg,
        encode_fn=fake_encode,
        rerank_score_fn=fake_rerank,
        repo_root=REPO,
    )
    assert retriever.multifield.available
    ret = retriever.retrieve(
        {"query": "transport supply demand", "bindings": "cost:C1", "constraints": "transport_demand_ge"},
        exclude_id=99,
    )
    assert ret.hits
    assert ret.hits_bm25
    assert ret.hits_emb_query or ret.hits_emb_bindings or ret.hits_emb_constraints
    assert ret.hits_fused
    assert ret.hits_reranked


def test_agentic_pipeline_dry_run_produces_draft_and_code():
    from sdc.retrieval import build_hybrid_retriever

    rel = "Test_Dataset/Large-scale-or/Others_example/Others3/value.csv"
    if not (REPO / rel).is_file():
        return
    rows = [
        {
            "instance_id": 1,
            "Query": "knapsack maximize value weight limit",
            "Problem Type": "Others -Knapsack",
            "Dataset_address": rel,
            "Label-model": "max value",
        },
        {
            "instance_id": 2,
            "Query": "workforce scheduling hours",
            "Problem Type": "Others -Workforce scheduling",
            "Dataset_address": "Test_Dataset/Large-scale-or/Others_example/Others2/44.csv",
            "Label-model": "schedule",
        },
    ]
    retriever = build_hybrid_retriever(
        rows,
        {
            "mode": "agentic_bm25",
            "top_k": 1,
            "recall_k": 2,
            "filter_by_type": False,
        },
        repo_root=REPO,
    )
    runner = LLMRunner(dry_run=True)
    result = run_sdc_pipeline(
        {
            "instance_id": 76,
            "Query": "Select items to maximize their value under a weight limit.",
            "Problem Type": "Others -Knapsack",
            "Dataset_address": rel,
        },
        runner,
        use_classification=False,
        use_rag=True,
        retriever=retriever,
        never_abort=True,
        repo_root=REPO,
        rag_mode="agentic_bm25",
    )
    assert result.status == "ok"
    assert result.code
    assert "draft_plan" in result.extra
    assert "retrieval_query" in result.extra
    assert "Bindings:" in result.extra["retrieval_query"]
    assert result.stages.get("draft", 0) >= 0
    assert result.stages.get("refine", 0) >= 0
    stages = {c.stage for c in result.calls}
    assert "data_planner_draft" in stages
    assert "data_planner_refine" in stages


def test_legacy_mode_single_planner_call():
    rel = "Test_Dataset/Large-scale-or/NRM_testing/NRM6/RestaurantSalesreport.csv"
    if not (REPO / rel).is_file():
        return
    runner = LLMRunner(dry_run=True)
    result = run_sdc_pipeline(
        {
            "instance_id": 0,
            "Query": "Maximize revenue under inventory and demand.",
            "Problem Type": "NRM",
            "Dataset_address": rel,
        },
        runner,
        use_classification=False,
        use_rag=False,
        never_abort=True,
        repo_root=REPO,
        rag_mode="legacy_bm25",
    )
    assert result.status == "ok"
    planner_stages = [c.stage for c in result.calls if "planner" in c.stage]
    assert planner_stages == ["data_planner"]
    assert "draft_plan" not in result.extra


def test_splits_no_leakage():
    from sdc.run import load_sdc_config, load_benchmark, make_splits, dataset_group_key

    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    splits = make_splits(cfg, df)
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert len(train) + len(val) + len(test) == len(df)
    # Only enforce folder anti-leakage on non-empty addresses (prose_only may share "")
    split_map = {}
    for name, ids in [("train", train), ("val", val), ("test", test)]:
        for i in ids:
            addr = str(df.loc[i, "Dataset_address"])
            if not addr.strip():
                continue
            gk = dataset_group_key(addr)
            if not gk.strip():
                continue
            split_map.setdefault(gk, set()).add(name)
    for gk, splits_seen in split_map.items():
        assert len(splits_seen) == 1, f"group {gk} leaked across {splits_seen}"


def test_split_target_ratios():
    from sdc.run import load_sdc_config, load_benchmark, make_splits

    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    splits = make_splits(cfg, df)
    n = len(df)
    n_tr, n_va, n_te = len(splits["train"]), len(splits["val"]), len(splits["test"])
    assert n_tr + n_va + n_te == n
    # Group-level rounding: allow slack around 90/5/5
    assert 0.80 <= n_tr / n <= 0.95
    assert 0.02 <= n_va / n <= 0.15
    assert 0.02 <= n_te / n <= 0.15


def test_rbf_kernel_and_gp_ei():
    import numpy as np
    from sdc.bo import (
        rbf_kernel,
        gp_posterior,
        expected_improvement,
        encode_rag_params,
        decode_rag_params,
        gp_ei_suggest,
    )

    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    K = rbf_kernel(X, X, lengthscale=0.5, variance=1.0)
    assert K.shape == (2, 2)
    assert abs(K[0, 0] - 1.0) < 1e-9
    assert K[0, 1] < K[0, 0]

    y = np.array([0.2, 0.9])
    mu, sigma = gp_posterior(X, y, np.array([[0.8, 0.8]]), lengthscale=0.5)
    assert mu.shape == (1,)
    assert sigma.shape == (1,)
    assert sigma[0] >= 0

    ei = expected_improvement(np.array([1.0]), np.array([0.2]), best=0.9, xi=0.01)
    assert ei[0] > 0

    params = {
        "top_k": 3,
        "recall_k": 20,
        "rrf_k": 60,
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
        "planner_retries": 2,
        "mode": "agentic_bm25",
        "draft": {"query_char_limit": 300},
        "rerank": {"enabled": True},
    }
    x = encode_rag_params(params)
    back = decode_rag_params(x)
    assert back["top_k"] == 3
    assert back["mode"] == "agentic_bm25"

    rng = __import__("random").Random(0)
    trials = []
    for i in range(6):
        p = gp_ei_suggest(trials, rng, n_candidates=16, n_random_warmup=3)
        trials.append({"fitness": 0.1 * i, **p})
    nxt = gp_ei_suggest(trials, rng, n_candidates=32, n_random_warmup=3)
    assert 1 <= nxt["top_k"] <= 5
    assert "mode" in nxt


def test_score_generated_code_empty():
    from sdc.scoring import score_generated_code

    out = score_generated_code("", 100.0, "")
    assert out["correct"] == 0
    assert out["error"] == "no code"


def test_evaluate_individual_respects_score_with_gurobi_flag():
    from sdc.evolve import PromptIndividual, evaluate_individual
    from sdc.pipeline import LLMRunner

    # Minimal synthetic row that dry-run pipeline can touch; skip Gurobi.
    cfg_prompts = {
        "classifier": "Return NRM",
        "data_planner": "{}",
        "modeler": "{}",
        "bare_codegen": "code",
    }
    runner = LLMRunner(cfg=None, dry_run=True, prompts=cfg_prompts)
    # Use a real LSOR row if available so schema extract works
    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    if not bench.is_file():
        return
    df = pd.read_csv(bench).head(1)
    row = df.iloc[0].to_dict()
    row["instance_id"] = int(df.index[0])
    ind = PromptIndividual(version="t", prompts=cfg_prompts, rag_params={"top_k": 1, "mode": "legacy_bm25"})
    out = evaluate_individual(
        ind,
        [row],
        runner,
        [row],
        weights={"objective_accuracy": 0.7, "classification_accuracy": 0.15, "plan_valid_rate": 0.1, "cost_saving": 0.05},
        score_with_gurobi=False,
    )
    assert out.fitness is not None
    assert out.metadata.get("score_with_gurobi") is False
    assert out.metadata.get("n_scored_objectives", 0) == 0


def test_canonicalize_vtype_and_render_no_lowercase_grb():
    from sdc.ir_codegen import canonicalize_vtype, normalize_model_ir, render_ir_code
    from sdc.pipeline import extract_schema, build_heuristic_plan

    assert canonicalize_vtype("continuous") == "CONTINUOUS"
    assert canonicalize_vtype("integer") == "INTEGER"
    assert canonicalize_vtype("I") == "INTEGER"
    assert canonicalize_vtype("bin") == "BINARY"

    ir = normalize_model_ir(
        {
            "sense": "Maximize",
            "variables": [{"name": "x", "vtype": "continuous", "lb": 0}],
            "objective": {"coeff_binding": "obj_coeff"},
            "constraints": [{"recipe": "per_index_ub", "ub_binding": "demand_ub"}],
        },
        "NRM",
    )
    assert ir["variables"][0]["vtype"] == "CONTINUOUS"
    assert ir["sense"] == "maximize"

    rel = "Test_Dataset/Large-scale-or/NRM_testing/NRM1/MobileSalesDataset.csv"
    if not (REPO / rel).is_file():
        return
    schema = extract_schema(rel, REPO)
    plan = build_heuristic_plan(schema, "NRM")
    code = render_ir_code("NRM", schema, plan, ir, str(REPO))
    assert "GRB.CONTINUOUS" in code or "GRB.INTEGER" in code or "GRB.BINARY" in code
    assert "GRB.continuous" not in code
    assert "GRB.integer" not in code
    assert "GRB.binary" not in code


def test_hybrid_escape_on_unconstructable_ir():
    from sdc.pipeline import LLMRunner, run_sdc_pipeline

    root = REPO if (REPO / "Test_Dataset").is_dir() else REPO.parent
    bench = root / "Test_Dataset/unified/benchmark.csv"
    if not bench.is_file():
        bench = root / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    if not bench.is_file():
        return
    df = pd.read_csv(bench)
    row = df.iloc[0].to_dict()
    row["instance_id"] = 0
    runner = LLMRunner(cfg=None, dry_run=True, prompts={
        "data_planner": "{}",
        "modeler": "{}",
        "data_planner_draft": "{}",
        "data_planner_refine": "{}",
        "bare_codegen": "bare",
    })
    res = run_sdc_pipeline(
        row, runner,
        use_classification=False, use_rag=False,
        never_abort=True,
        rag_mode="legacy_bm25", codegen_mode="ir_recipes",
        hybrid_escape=True,
        repo_root=root,
    )
    assert res.code
    # dry-run Others with empty bindings → ir_unconstructable → bare_escape
    if res.extra.get("ir_unconstructable"):
        assert res.extra.get("codegen_path") in ("bare_escape", "bare_escape_after_ir_fail", "ir_recipes")


def test_map_parallel_preserves_order_and_resolve_workers():
    from sdc.parallel import map_parallel, resolve_workers

    assert resolve_workers(1) == 1
    assert resolve_workers(0) == 1
    assert resolve_workers(4, {"common": {"max_workers": 2}}) == 4
    assert resolve_workers(None, {"common": {"max_workers": 3}}) == 3

    def _square(x: int) -> int:
        return x * x

    items = list(range(12))
    assert map_parallel(_square, items, workers=1) == [x * x for x in items]
    assert map_parallel(_square, items, workers=4) == [x * x for x in items]


def test_run_log_uses_scorer_gold_objective_field():
    """The formal scorer reads ``gold_objective``, not an ad-hoc alias."""
    from contextlib import contextmanager
    from sdc.pipeline import InstanceResult
    from sdc.run import write_instance_jsonl

    class FakeRecord:
        def __init__(self):
            self.values = {}
            self.extra = {}

        def set(self, **kwargs):
            self.values.update(kwargs)

    class FakeLog:
        def __init__(self):
            self.record = FakeRecord()
            self.instance_kwargs = {}

        @contextmanager
        def instance(self, **kwargs):
            self.instance_kwargs = kwargs
            yield self.record

    log = FakeLog()
    row = {
        "instance_id": 7,
        "Query": "minimize cost",
        "Problem Type": "TP",
        "Dataset_address": "Test_Dataset/example.csv",
        "Label-objective": "123.45",
    }
    write_instance_jsonl(
        log,
        row,
        InstanceResult(instance_id=7, query="minimize cost", gold_type="TP"),
        "sdc_full",
    )
    assert log.instance_kwargs["gold_objective"] == "123.45"
    assert "label_objective" not in log.instance_kwargs


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
