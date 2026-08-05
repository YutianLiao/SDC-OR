"""Tests for IR codegen, geom fitness, attribution, joint path, no-type oracle."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]


def test_ir_nrm_causal_sense_and_constraint():
    from sdc.ir_codegen import default_model_ir, verify_model_ir
    from sdc.pipeline import extract_schema, build_heuristic_plan
    from sdc.templates import render_code

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench)
    nrm = df[df["Problem Type"].astype(str).str.startswith("NRM")].head(1)
    assert len(nrm)
    addr = str(nrm.iloc[0]["Dataset_address"])
    schema = extract_schema(addr)
    plan = build_heuristic_plan(schema, "NRM")
    ir = default_model_ir("NRM")
    ok, errs = verify_model_ir(plan, ir)
    assert ok, errs

    c_max = render_code("NRM", schema, plan, ir, str(REPO), codegen_mode="ir_recipes")
    ir_min = copy.deepcopy(ir)
    ir_min["sense"] = "minimize"
    c_min = render_code("NRM", schema, plan, ir_min, str(REPO), codegen_mode="ir_recipes")
    assert "MAXIMIZE" in c_max
    assert "MINIMIZE" in c_min
    assert c_max != c_min

    ir_one = copy.deepcopy(ir)
    ir_one["constraints"] = [ir["constraints"][0]]  # drop one per_index_ub
    c_one = render_code("NRM", schema, plan, ir_one, str(REPO), codegen_mode="ir_recipes")
    assert c_one.count("addConstr") < c_max.count("addConstr")

    # D3: no CSV numeric literals from table values
    assert "read_csv" in c_max


def test_ir_unknown_recipe_fail_closed():
    from sdc.ir_codegen import verify_model_ir, default_model_ir
    from sdc.templates import example_data_plan

    plan = example_data_plan("NRM")
    ir = default_model_ir("NRM")
    ir["constraints"] = [{"recipe": "not_a_real_recipe"}]
    ok, errs = verify_model_ir(plan, ir)
    assert not ok
    assert any("unknown recipe" in e for e in errs)


def test_legacy_vs_ir_mode_switch():
    from sdc.pipeline import extract_schema, build_heuristic_plan
    from sdc.ir_codegen import default_model_ir
    from sdc.templates import render_code

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench)
    nrm = df[df["Problem Type"].astype(str).str.startswith("NRM")].head(1)
    schema = extract_schema(str(nrm.iloc[0]["Dataset_address"]))
    plan = build_heuristic_plan(schema, "NRM")
    ir = default_model_ir("NRM")
    legacy = render_code("NRM", schema, plan, ir, str(REPO), codegen_mode="legacy_template")
    ir_code = render_code("NRM", schema, plan, ir, str(REPO), codegen_mode="ir_recipes")
    assert "gp.Model" in legacy and "gp.Model" in ir_code
    assert "nrm_ir" in ir_code or "NRM" in ir_code


def test_tp_ap_flp_ir_switch_recipe():
    from sdc.ir_codegen import default_model_ir
    from sdc.pipeline import extract_schema, build_heuristic_plan
    from sdc.templates import render_code

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench)

    def first(prefix):
        sub = df[df["Problem Type"].astype(str).str.startswith(prefix)].head(1)
        return sub

    for fam, prefix in (("TP", "TP"), ("AP", "AP"), ("FLP", "UFLP")):
        sub = first(prefix)
        if not len(sub):
            continue
        schema = extract_schema(str(sub.iloc[0]["Dataset_address"]))
        plan = build_heuristic_plan(schema, fam)
        ir = default_model_ir(fam)
        full = render_code(fam, schema, plan, ir, str(REPO), codegen_mode="ir_recipes")
        ir2 = copy.deepcopy(ir)
        ir2["constraints"] = ir["constraints"][:1]
        partial = render_code(fam, schema, plan, ir2, str(REPO), codegen_mode="ir_recipes")
        assert full.count("addConstr") >= partial.count("addConstr")


def test_others_generic_multi_table_and_recipes():
    from sdc.pipeline import extract_schema, build_heuristic_plan, _others_ir_from_plan
    from sdc.templates import render_code

    # Others knapsack-like
    rel = "Test_Dataset/Large-scale-or/Others_example/Others3/value.csv"
    path = REPO / rel
    if not path.is_file():
        pytest.skip("Others3 missing")
    schema = extract_schema(rel)
    plan = build_heuristic_plan(schema, "Others")
    ir = _others_ir_from_plan(plan)[0]
    code = render_code("Others", schema, plan, ir, str(REPO), codegen_mode="ir_recipes")
    assert "generic_ir" in code or "gp.Model" in code
    assert "read_csv" in code
    assert "stub" not in code.lower() or "Optimal objective" in code


def test_no_type_routing_forces_others():
    from sdc.pipeline import LLMRunner, run_sdc_pipeline

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench)
    tp = df[df["Problem Type"].astype(str).str.startswith("TP")].head(1)
    row = tp.iloc[0].to_dict()
    row["instance_id"] = int(tp.index[0])
    runner = LLMRunner(cfg=None, dry_run=True, prompts={
        "classifier": "x", "data_planner": "{}", "modeler": "{}",
        "data_planner_draft": "{}", "data_planner_refine": "{}",
    })
    res = run_sdc_pipeline(
        row, runner,
        use_classification=False, use_rag=False, oracle_type=False,
        no_type_routing=True, never_abort=True,
        rag_mode="legacy_bm25", codegen_mode="ir_recipes",
    )
    assert res.predicted_type == "Others"
    assert res.extra.get("routing_mode") == "no_type"
    assert res.code
    assert "Optimal objective" in res.code or "gp.Model" in res.code or "generic_ir" in res.code


def test_joint_plan_model_parses_both():
    from sdc.pipeline import LLMRunner, run_sdc_pipeline, build_corpus_from_rows

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench).head(3)
    rows = []
    for i, r in df.iterrows():
        d = r.to_dict()
        d["instance_id"] = int(i)
        rows.append(d)
    runner = LLMRunner(cfg=None, dry_run=True, prompts={
        "classifier": "x",
        "data_planner": "{}",
        "modeler": "{}",
        "planner_modeler_joint": "joint",
        "data_planner_draft": "{}",
        "data_planner_refine": "{}",
    })
    idx = build_corpus_from_rows(rows)
    res = run_sdc_pipeline(
        rows[0], runner,
        use_classification=False, use_rag=True, oracle_type=True,
        rag_index=idx, joint_plan_model=True, never_abort=True,
        rag_mode="legacy_bm25",
    )
    assert res.data_plan is not None
    assert res.model_spec is not None
    assert res.code


def test_geom_metrics_skip_missing_type():
    from sdc.metrics import compute_val_type_metrics, geometric_mean

    assert abs(geometric_mean([1.0, 1.0]) - 1.0) < 1e-6
    rows = [
        {"Problem Type": "NRM"},
        {"Problem Type": "NRM"},
        {"Problem Type": "TP"},
    ]
    per = [
        {"cls": 1, "plan": 1, "obj": 1, "ir": 1},
        {"cls": 0, "plan": 1, "obj": 0, "ir": 1},
        {"cls": 1, "plan": 1, "obj": 1, "ir": 0},
    ]
    m = compute_val_type_metrics(rows, per)
    assert set(m["T_val"]) == {"NRM", "TP"}
    assert "RA" not in m["T_val"]
    assert m["fitness"] == m["obj_star"]
    assert m["n_by_type"]["NRM"] == 2


def test_type_geom_pareto_and_attribution_seed():
    from sdc.evolve import (
        PromptIndividual,
        bottleneck_sample_module,
        load_hint_library,
        hints_for_module,
        type_geom_pareto_select,
        _child_record,
        _attribution_report,
    )

    rng = random.Random(0)
    a = PromptIndividual("a", {}, {}, cls_star=0.9, plan_star=0.5, obj_star=0.5, fitness=0.5)
    b = PromptIndividual("b", {}, {}, cls_star=0.5, plan_star=0.9, obj_star=0.5, fitness=0.5)
    c = PromptIndividual("c", {}, {}, cls_star=0.4, plan_star=0.4, obj_star=0.4, fitness=0.4)
    parent = type_geom_pareto_select([a, b, c], rng)
    assert parent.version in ("a", "b")  # c dominated

    lib = load_hint_library()
    assert len(lib) >= 8
    legacy_draft = hints_for_module(lib, "data_planner_draft", "legacy_bm25")
    assert legacy_draft == []
    agentic_draft = hints_for_module(lib, "data_planner_draft", "agentic_hybrid_rerank")
    assert len(agentic_draft) >= 1

    # Low cls → prefer classifier under bottleneck
    weak_cls = PromptIndividual("w", {}, {}, cls_star=0.1, plan_star=0.9, obj_star=0.9, fitness=0.9)
    counts = {"classifier": 0}
    for i in range(40):
        mod, _ = bottleneck_sample_module(
            weak_cls,
            ["classifier", "data_planner", "modeler"],
            "legacy_bm25",
            random.Random(i),
            policy="bottleneck_sample",
        )
        if mod == "classifier":
            counts["classifier"] += 1
    assert counts["classifier"] >= 10

    child = PromptIndividual(
        "v1", {}, {}, cls_star=0.2, plan_star=0.9, obj_star=0.9, fitness=0.9,
        mutated_module="classifier", hint_id="h1", hint_text="x",
    )
    rec = _child_record(child, weak_cls, notes="test")
    assert rec["delta_primary"] == pytest.approx(0.1)
    assert _attribution_report([rec])["by_module"]["classifier"]["n_mutates"] == 1


def test_evaluate_fitness_is_obj_star():
    from sdc.evolve import PromptIndividual, evaluate_individual
    from sdc.pipeline import LLMRunner

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench).head(2)
    rows = []
    for i, r in df.iterrows():
        d = r.to_dict()
        d["instance_id"] = int(i)
        rows.append(d)
    runner = LLMRunner(cfg=None, dry_run=True, prompts={
        "classifier": "NRM", "data_planner": "{}", "modeler": "{}",
        "data_planner_draft": "{}", "data_planner_refine": "{}",
    })
    ind = PromptIndividual("t", prompts=runner.prompts, rag_params={"top_k": 1, "mode": "legacy_bm25"})
    out = evaluate_individual(
        ind, rows, runner, rows,
        score_with_gurobi=False,
        codegen_mode="ir_recipes",
    )
    assert out.fitness == out.obj_star
    assert "T_val" in out.metadata


def test_rag_survey_smoke(tmp_path):
    from sdc.rag_eval import survey_retrieval, aggregate_judge

    bench = REPO / "Test_Dataset/Large-scale-or/Large-scale-or-101.csv"
    df = pd.read_csv(bench).head(4)
    rows = []
    for i, r in df.iterrows():
        d = r.to_dict()
        d["instance_id"] = int(i)
        rows.append(d)
    out = survey_retrieval(
        rows[:2], rows[2:],
        {"mode": "legacy_bm25", "top_k": 1, "bm25_k1": 1.2, "bm25_b": 0.75, "filter_by_type": True},
        split="val",
        modes=["legacy_bm25"],
        repo_root=REPO,
    )
    assert any(r.get("mode") == "legacy_bm25" for r in out)
    assert any(r.get("filter_by_type") is False for r in out)
    assert aggregate_judge([])["n"] == 0
