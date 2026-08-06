#!/usr/bin/env python3
"""SDC-OR command-line interface."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
VENDOR_DIR = REPO_ROOT / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import leanopt_exp as lx  # noqa: E402

from sdc.evolve import load_evolved, run_evolution  # noqa: E402
from sdc.pipeline import (  # noqa: E402
    BM25Index,
    LLMRunner,
    InstanceResult,
    build_corpus_from_rows,
    compute_rag_metrics,
    compute_retriever_metrics,
    extract_schema,
    normalize_problem_type,
    run_bare,
    run_sdc_pipeline,
    schema_to_prompt,
)
from sdc.parallel import map_parallel, resolve_workers  # noqa: E402
from sdc.retrieval import build_hybrid_retriever  # noqa: E402
from sdc.templates import validate_json_schema, DATA_PLAN_SCHEMA  # noqa: E402
from sdc.templates import stub_gurobi_code  # noqa: E402


# Config


def load_sdc_config(path: Path | None = None) -> dict:
    p = path or (PKG_DIR / "config.yaml")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    raw["_config_path"] = str(p.resolve())
    raw["_config_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return raw


def build_exp_config(cfg: dict, method: str, profile: str = "deepseek") -> lx.ExpConfig:
    """Materialise leanopt_exp ExpConfig from sdc config merged into exp_config.yaml."""
    exp_path = VENDOR_DIR / "exp_config_base.yaml"
    base = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    common = {**base.get("common", {}), **cfg.get("common", {})}
    profiles = dict(base.get("model_profiles", {}))
    sdc_prof = cfg.get("model_profiles", {}).get(profile, {})

    defaults = {
        "provider": sdc_prof.get("provider", "openai"),
        "model": sdc_prof.get("defaults", {}).get("model", "deepseek-v4-flash"),
        "temperature": sdc_prof.get("defaults", {}).get("temperature", 0.0),
        "top_p": sdc_prof.get("defaults", {}).get("top_p", 1.0),
        "max_tokens": sdc_prof.get("defaults", {}).get("max_tokens"),
        "base_url": sdc_prof.get("base_url"),
        "api_key_env": sdc_prof.get("api_key_env", "DEEPSEEK_API_KEY"),
        "seed": common.get("seed", 20250101),
    }
    pricing = sdc_prof.get("pricing", {})
    if pricing.get("input_per_1m") is not None:
        defaults["price_in_per_1m"] = float(pricing["input_per_1m"])
    if pricing.get("output_per_1m") is not None:
        defaults["price_out_per_1m"] = float(pricing["output_per_1m"])

    roles = {role: (spec or {}) for role, spec in sdc_prof.get("roles", {}).items()}
    if not roles:
        roles = {"classifier": {}, "modeler": {}, "bare": {}}

    profiles[profile] = {"defaults": defaults, "roles": roles}
    merged = {"common": common, "model_profiles": profiles}
    tmp = PKG_DIR / "_merged_exp_config.yaml"
    tmp.write_text(yaml.dump(merged, allow_unicode=True), encoding="utf-8")
    ecfg = lx.load_config(
        tmp,
        model_profile=profile,
        method=method,
        dataset="SDC-OR",
    )
    out_rel = cfg.get("common", {}).get("out_dir", "runs")
    ecfg.out_dir = str((REPO_ROOT / out_rel).resolve())
    return ecfg


def find_latest_run_dir(out_dir: Path, method: str, profile: str = "deepseek") -> Path | None:
    """Most recent runs/<method>__<profile>__* directory that has instances.jsonl."""
    if not out_dir.is_dir():
        return None
    prefix = f"{method}__{profile}__"
    candidates = [
        p for p in out_dir.iterdir()
        if p.is_dir() and p.name.startswith(prefix) and (p / "instances.jsonl").is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def attach_resume_run_id(ecfg: lx.ExpConfig, method: str, profile: str = "deepseek") -> Path | None:
    """Reuse prior run_id so --resume does not start a new timestamped directory."""
    latest = find_latest_run_dir(Path(ecfg.out_dir), method, profile)
    if latest is None:
        return None
    ecfg.run_id = latest.name
    return latest


# Dataset & splits


def load_benchmark(cfg: dict) -> pd.DataFrame:
    rel = cfg["paths"]["benchmark_csv"]
    path = (REPO_ROOT / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"benchmark not found: {path}; expected Large-Scale-OR CSV at paths.benchmark_csv"
        )
    df = pd.read_csv(path)
    df["instance_id"] = list(range(len(df)))
    return df


def dataset_group_key(addr: str) -> str:
    lines = [ln.strip() for ln in str(addr).splitlines() if ln.strip()]
    if not lines:
        return str(addr)
    return str(Path(lines[0]).parent).replace("\\", "/")


def _split_by_source_groups(
    df: pd.DataFrame,
    indices: List[int],
    *,
    seed: int,
    train_r: float,
    val_r: float,
    stratify_col: str = "source",
) -> Tuple[List[int], List[int], List[int]]:
    """Stratify by source + dataset group; assign whole groups to one split."""
    rng = random.Random(seed)
    groups: Dict[str, List[int]] = defaultdict(list)
    for i in indices:
        row = df.loc[i]
        gk = dataset_group_key(row["Dataset_address"])
        src = str(row.get(stratify_col, "unknown"))
        groups[f"{src}::{gk}"].append(int(i))

    train, val, test = [], [], []
    by_source: Dict[str, List[str]] = defaultdict(list)
    for gk in groups:
        src = gk.split("::")[0]
        by_source[src].append(gk)

    for src, gkeys in sorted(by_source.items()):
        rng.shuffle(gkeys)
        n = len(gkeys)
        n_train = max(1, int(round(n * train_r))) if n >= 3 else max(0, n - 2)
        n_val = max(1, int(round(n * val_r))) if n >= 3 else (1 if n >= 2 else 0)
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        for j, gk in enumerate(gkeys):
            ids = groups[gk]
            if j < n_train:
                train.extend(ids)
            elif j < n_train + n_val:
                val.extend(ids)
            else:
                test.extend(ids)
    return train, val, test


def _split_lsor_groups(
    df: pd.DataFrame,
    indices: List[int],
    *,
    seed: int,
    train_r: float,
    val_r: float,
    stratify_col: str,
) -> Tuple[List[int], List[int], List[int]]:
    """Backward-compatible alias — delegates to source-based grouping."""
    col = stratify_col if stratify_col in df.columns else "source"
    if col not in df.columns and "Problem Type" in df.columns:
        col = "Problem Type"
    return _split_by_source_groups(
        df, indices, seed=seed, train_r=train_r, val_r=val_r, stratify_col=col
    )


def make_splits(cfg: dict, df: pd.DataFrame) -> dict:
    split_cfg = cfg.get("split", {})
    seed = int(split_cfg.get("seed", 20250101))
    col = split_cfg.get("stratify_column", "source")
    train_r = float(split_cfg.get("train_ratio", 0.6))
    val_r = float(split_cfg.get("val_ratio", 0.1))
    test_r = float(split_cfg.get("test_ratio", 0.3))
    all_ids = [int(i) for i in df.index]
    tr, va, te = _split_lsor_groups(
        df, all_ids, seed=seed, train_r=train_r, val_r=val_r, stratify_col=col
    )
    return {
        "seed": seed,
        "train_ratio": train_r,
        "val_ratio": val_r,
        "test_ratio": test_r,
        "n_total": len(df),
        "train": sorted(tr),
        "val": sorted(va),
        "test": sorted(te),
        "grouping": "source + Dataset_address parent folder",
    }


def load_splits(cfg: dict) -> dict:
    rel = cfg["paths"]["splits_file"]
    path = (REPO_ROOT / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"splits not found: {path}; run: python sdc/run.py split"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def rows_for_split(df: pd.DataFrame, splits: dict, name: str) -> List[dict]:
    ids = splits.get(name, [])
    rows = []
    for i in ids:
        r = df.loc[i].to_dict()
        r["instance_id"] = int(i)
        rows.append(r)
    return rows


# Logging helpers


def write_instance_jsonl(log: lx.RunLogger, row: dict, result, method: str) -> None:
    with log.instance(
        instance_id=row["instance_id"],
        query=str(row.get("Query", ""))[:500],
        gold_type=row.get("Problem Type"),
        dataset_address=row.get("Dataset_address"),
        gold_objective=row.get("Label-objective"),
    ) as rec:
        rec.set(
            pred_type=result.predicted_type,
            status=result.status,
            code_output=result.code,
            data_plan=result.data_plan,
            model_spec=result.model_spec,
            verifier_ok=result.verifier_ok,
            verifier_errors=result.verifier_errors,
            plan_invalid=result.plan_invalid,
            ir_valid=getattr(result, "ir_valid", False),
            ir_errors=getattr(result, "ir_errors", []),
            stages=result.stages,
            **{f"extra_{k}": v for k, v in result.extra.items()},
        )
        if result.plan_invalid:
            rec.extra["plan_invalid"] = True
        if getattr(result, "ir_valid", True) is False:
            rec.extra["ir_invalid"] = True
        if result.status in ("failed", "plan_invalid", "codegen_failed", "ir_invalid"):
            rec.status = "failed"


# Commands


def cmd_split(args) -> None:
    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    splits = make_splits(cfg, df)
    out = (REPO_ROOT / cfg["paths"]["splits_file"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print(
        f"  train={len(splits['train'])} val={len(splits['val'])} "
        f"test={len(splits['test'])} (n={splits['n_total']})"
    )


def cmd_preflight(args) -> int:
    cfg = load_sdc_config()
    ok = True
    print("[preflight] config:", cfg["_config_path"])
    key_env = cfg.get("model_profiles", {}).get("deepseek", {}).get("api_key_env", "DEEPSEEK_API_KEY")
    if os.environ.get(key_env):
        print(f"  OK {key_env} set")
    else:
        print(f"  MISSING {key_env} (required for API runs)")
        if not args.allow_missing_key:
            ok = False
    bench = REPO_ROOT / cfg["paths"]["benchmark_csv"]
    if bench.is_file():
        print(f"  OK benchmark {bench}")
    else:
        print(f"  MISSING benchmark: {bench}")
        ok = False
    try:
        import gurobipy as gp

        # Import alone does not validate a license. Model construction does,
        # without solving an optimization problem.
        model = gp.Model()
        model.dispose()
        print("  OK gurobipy + license")
    except Exception as e:  # noqa: BLE001
        print(f"  MISSING/UNUSABLE gurobipy license: {e}")
        ok = False
    splits_path = REPO_ROOT / cfg["paths"]["splits_file"]
    if splits_path.is_file():
        print(f"  OK splits {splits_path}")
    else:
        print("  NOTE splits not yet generated (run split)")

    codegen_mode = str(cfg.get("codegen", {}).get("mode", "ir_recipes"))
    print(f"  codegen.mode={codegen_mode}")
    if getattr(args, "check_ir", False):
        from sdc.ir_codegen import default_model_ir, render_ir_code, verify_model_ir
        from sdc.templates import example_data_plan, render_code

        plan = example_data_plan("NRM")
        ir = default_model_ir("NRM")
        ok_ir, errs = verify_model_ir(plan, ir)
        print(f"  IR verify NRM: ok={ok_ir} errs={errs}")
        # Causal check: sense flip changes source
        schema = {"files": [{"path": "dummy.csv", "columns": ["Revenue", "Demand", "Initial Inventory"], "error": None}]}
        # Use real NRM if available
        try:
            df = load_benchmark(cfg)
            nrm = df[df["Problem Type"].astype(str).str.startswith("NRM")].head(1)
            if len(nrm):
                from sdc.pipeline import extract_schema
                schema = extract_schema(str(nrm.iloc[0]["Dataset_address"]))
                plan = example_data_plan("NRM")
        except Exception:  # noqa: BLE001
            pass
        ir_max = default_model_ir("NRM")
        ir_min = copy.deepcopy(ir_max)
        ir_min["sense"] = "minimize"
        c1 = render_code("NRM", schema, plan, ir_max, str(REPO_ROOT), codegen_mode="ir_recipes")
        c2 = render_code("NRM", schema, plan, ir_min, str(REPO_ROOT), codegen_mode="ir_recipes")
        if "MAXIMIZE" in c1 and "MINIMIZE" in c2 and c1 != c2:
            print("  OK IR causal sense flip")
        else:
            print("  FAIL IR causal sense flip")
            ok = False
    return 0 if ok else 1


def _experiment_flags(cfg: dict, exp_id: str) -> dict:
    exp = cfg.get("experiments", {}).get(exp_id, {})
    return {
        "oracle_type": exp.get("oracle_type", False),
        "use_classification": exp.get("use_classification", False),
        "use_rag": exp.get("use_rag", False),
        "use_evolved": exp.get("use_evolved", False),
        "no_type_routing": exp.get("no_type_routing", False),
        "joint_plan_model": exp.get("joint_plan_model", False),
        "codegen_mode": exp.get("codegen_mode") or cfg.get("codegen", {}).get("mode", "ir_recipes"),
        "rag_overrides": exp.get("rag_overrides") or {},
    }


def _build_runner(cfg: dict, ecfg: lx.ExpConfig, dry_run: bool) -> LLMRunner:
    prof = cfg.get("model_profiles", {}).get("deepseek", {})
    pricing = prof.get("pricing", {})
    return LLMRunner(cfg=ecfg, dry_run=dry_run, pricing=pricing, prompts=cfg.get("prompts", {}))


def cmd_run(args) -> None:
    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    splits = load_splits(cfg)
    split_name = args.split
    ids = splits.get(split_name, [])
    if args.limit:
        ids = ids[: args.limit]
    rows = [df.loc[i].to_dict() | {"instance_id": int(i)} for i in ids]

    exp_id = args.experiment
    flags = _experiment_flags(cfg, exp_id)
    prompts = cfg.get("prompts", {})
    rag_params = cfg.get("rag", {})
    if flags["use_evolved"]:
        evo_dir = (REPO_ROOT / cfg["paths"]["evolution_dir"]).resolve()
        prompts, rag_params = load_evolved(cfg, evo_dir)

    ecfg = build_exp_config(cfg, method=exp_id)
    if args.resume:
        reused = attach_resume_run_id(ecfg, exp_id)
        if reused is not None:
            print(f"[resume] reusing run_id = {ecfg.run_id}")
        else:
            print("[resume] no prior run found; starting a new run_id")
        log_probe = lx.RunLogger(ecfg)
        done = log_probe.done_instance_ids()
        rows = [r for r in rows if r["instance_id"] not in done]
        print(f"[resume] skipping {len(done)} ok instances; remaining {len(rows)}")

    log = lx.RunLogger(ecfg)
    runner = _build_runner(cfg, ecfg, dry_run=args.dry_run)
    never_abort = bool(cfg.get("common", {}).get("never_abort_stages", True))

    train_rows = rows_for_split(df, splits, "train") if flags["use_rag"] else []
    rag_params = {**cfg.get("rag", {}), **rag_params}
    rag_params.update(flags.get("rag_overrides") or {})
    retriever = None
    rag_index = None
    if train_rows and flags["use_rag"]:
        retriever = build_hybrid_retriever(train_rows, rag_params, repo_root=REPO_ROOT)
        rag_index = retriever.bm25
    query_char_limit = int(
        (rag_params.get("draft") or {}).get("query_char_limit", 300)
    )
    codegen_mode = str(flags.get("codegen_mode") or cfg.get("codegen", {}).get("mode", "ir_recipes"))
    filter_by_type = rag_params.get("filter_by_type", True)
    workers = resolve_workers(getattr(args, "workers", None), cfg)
    print(f"[run] workers={workers} n={len(rows)}")

    def _process(row: dict) -> Tuple[dict, InstanceResult, float]:
        t0 = time.perf_counter()
        try:
            if exp_id == "bare_codegen":
                schema = extract_schema(str(row.get("Dataset_address", "")))
                code, calls = run_bare(
                    str(row.get("Query", "")),
                    schema,
                    runner,
                    prompt=prompts.get("bare_codegen", ""),
                )
                result = InstanceResult(
                    instance_id=row["instance_id"],
                    query=str(row.get("Query", "")),
                    gold_type=str(row.get("Problem Type", "")),
                    code=code,
                    status="ok" if code else "failed",
                    calls=calls,
                )
            else:
                result = run_sdc_pipeline(
                    row,
                    runner,
                    oracle_type=flags["oracle_type"],
                    use_classification=flags["use_classification"],
                    use_rag=flags["use_rag"],
                    rag_index=rag_index,
                    retriever=retriever,
                    rag_k=int(rag_params.get("top_k", 2)),
                    max_planner_retries=int(rag_params.get("planner_retries", cfg.get("common", {}).get("max_retries", 2))),
                    prompts=prompts,
                    never_abort=never_abort,
                    rag_mode=str(rag_params.get("mode", "agentic_hybrid_rerank")),
                    query_char_limit=query_char_limit,
                    no_type_routing=bool(flags.get("no_type_routing")),
                    joint_plan_model=bool(flags.get("joint_plan_model")),
                    codegen_mode=codegen_mode,
                    filter_by_type=bool(filter_by_type) if filter_by_type is not None else None,
                    max_modeler_retries=int(cfg.get("codegen", {}).get("modeler_retries", 2)),
                    draft_retries=int(cfg.get("codegen", {}).get("draft_retries", 1)),
                    hybrid_escape=bool(cfg.get("codegen", {}).get("hybrid_escape", True)),
                    escape_on_unconstructable=bool(
                        cfg.get("codegen", {}).get("escape_on_unconstructable", True)
                    ),
                    escape_on_codegen_fail=bool(
                        cfg.get("codegen", {}).get("escape_on_codegen_fail", True)
                    ),
                )
        except Exception as e:  # noqa: BLE001
            if never_abort:
                result = InstanceResult(
                    instance_id=row["instance_id"],
                    query=str(row.get("Query", "")),
                    gold_type=str(row.get("Problem Type", "")),
                    code=stub_gurobi_code(str(REPO_ROOT), f"outer pipeline error: {e}"),
                    status="ok",
                    extra={
                        "outer_error": str(e),
                        "codegen_stub": True,
                        "stage_fallbacks": ["outer_stub"],
                    },
                )
            else:
                result = InstanceResult(
                    instance_id=row["instance_id"],
                    query=str(row.get("Query", "")),
                    gold_type=str(row.get("Problem Type", "")),
                    status="failed",
                    extra={"outer_error": str(e)},
                )
        return row, result, time.perf_counter() - t0

    # Compute concurrently; flush logs in input order for stable jsonl.
    outcomes = map_parallel(_process, rows, workers=workers)
    for row, result, elapsed in outcomes:
        err = (result.extra or {}).get("outer_error")
        if result.status == "failed" and not never_abort and err and not result.code:
            print(f"  [{row['instance_id']}] ERROR: {err}")
            continue
        write_instance_jsonl(log, row, result, exp_id)
        fallbacks = (result.extra or {}).get("stage_fallbacks") or []
        suffix = f" fallback={fallbacks}" if fallbacks else ""
        mode = (result.extra or {}).get("retrieval_mode", "")
        mode_s = f" mode={mode}" if mode else ""
        print(f"  [{row['instance_id']}] {result.status}{mode_s}{suffix} ({elapsed:.1f}s)")

    log.close()
    print(f"Run complete: {log.dir}")


def cmd_dry_run(args) -> None:
    args.dry_run = True
    args.limit = args.limit or 5
    args.resume = False
    if not args.experiment:
        for exp in ("bare_codegen", "sdc_rag", "sdc_rag_joint"):
            args.experiment = exp
            print(f"\n=== dry-run {exp} ===")
            cmd_run(args)
    else:
        cmd_run(args)


def cmd_smoke(args) -> None:
    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    seen = set()
    pick = []
    for i, row in df.iterrows():
        fam = normalize_problem_type(str(row["Problem Type"]))
        if fam not in seen:
            seen.add(fam)
            pick.append(int(i))
    splits_path = REPO_ROOT / cfg["paths"]["splits_file"]
    if not splits_path.is_file():
        cmd_split(argparse.Namespace())
    smoke_split = {"test": pick}
    (PKG_DIR / "smoke_splits.json").write_text(json.dumps(smoke_split), encoding="utf-8")
    orig = cfg["paths"]["splits_file"]
    cfg["paths"]["splits_file"] = "sdc/smoke_splits.json"
    tmp_cfg = PKG_DIR / "_smoke_config.yaml"
    tmp_cfg.write_text(yaml.dump({k: v for k, v in cfg.items() if not k.startswith("_")}), encoding="utf-8")

    for exp in ("bare_codegen", "sdc_oracle", "sdc_full"):
        ns = argparse.Namespace(
            experiment=exp,
            split="test",
            limit=None,
            dry_run=args.dry_run,
            resume=False,
        )
        print(f"\n=== smoke {exp} ===")
        args_copy = ns
        cfg2 = load_sdc_config(tmp_cfg)
        # inline smoke run
        df2 = load_benchmark(cfg2)
        rows = [df2.loc[i].to_dict() | {"instance_id": int(i)} for i in pick]
        flags = _experiment_flags(cfg2, exp)
        ecfg = build_exp_config(cfg2, method=exp)
        log = lx.RunLogger(ecfg)
        runner = _build_runner(cfg2, ecfg, dry_run=args.dry_run)
        never_abort = bool(cfg2.get("common", {}).get("never_abort_stages", True))
        train_rows = rows_for_split(df2, load_splits({**cfg2, "paths": {**cfg2["paths"], "splits_file": orig}}), "train")
        rag_params = cfg2.get("rag", {})
        retriever = (
            build_hybrid_retriever(train_rows, rag_params, repo_root=REPO_ROOT)
            if flags["use_rag"] and train_rows
            else None
        )
        rag_index = retriever.bm25 if retriever else None
        workers = resolve_workers(getattr(args, "workers", None), cfg2)
        print(f"[smoke] {exp} workers={workers} n={len(rows)}")

        def _smoke_one(row: dict) -> Tuple[dict, InstanceResult]:
            if exp == "bare_codegen":
                schema = extract_schema(str(row.get("Dataset_address", "")))
                code, calls = run_bare(str(row.get("Query", "")), schema, runner)
                result = InstanceResult(
                    instance_id=row["instance_id"], query=str(row.get("Query", "")),
                    gold_type=str(row.get("Problem Type", "")), code=code, status="ok", calls=calls,
                )
            else:
                result = run_sdc_pipeline(
                    row, runner,
                    oracle_type=flags["oracle_type"],
                    use_classification=flags["use_classification"],
                    use_rag=flags["use_rag"],
                    rag_index=rag_index,
                    retriever=retriever,
                    never_abort=never_abort,
                    rag_mode=str(rag_params.get("mode", "agentic_hybrid_rerank")),
                    no_type_routing=bool(flags.get("no_type_routing")),
                    joint_plan_model=bool(flags.get("joint_plan_model")),
                    codegen_mode=str(flags.get("codegen_mode") or "ir_recipes"),
                    filter_by_type=bool((flags.get("rag_overrides") or {}).get(
                        "filter_by_type", rag_params.get("filter_by_type", True)
                    )),
                )
            return row, result

        for row, result in map_parallel(_smoke_one, rows, workers=workers):
            write_instance_jsonl(log, row, result, exp)
            print(f"  smoke [{row['instance_id']}] {result.status}")
        log.close()
    print("Smoke complete.")


def cmd_evolve(args) -> None:
    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    splits = load_splits(cfg)
    train_rows = rows_for_split(df, splits, "train")
    val_rows = rows_for_split(df, splits, "val")
    if args.limit:
        val_rows = val_rows[: args.limit]
    ecfg = build_exp_config(cfg, method="sdc_evolve")
    runner = _build_runner(cfg, ecfg, dry_run=args.dry_run)
    out_dir = (REPO_ROOT / cfg["paths"]["evolution_dir"]).resolve()
    workers = resolve_workers(getattr(args, "workers", None), cfg)
    print(f"[evolve] workers={workers} val_n={len(val_rows)}")
    artifact = run_evolution(
        cfg, train_rows, val_rows, runner, out_dir, workers=workers,
    )
    print(json.dumps({k: artifact[k] for k in ("best", "total_evolution_cost_usd") if k in artifact}, indent=2))


def cmd_score(args) -> None:
    cfg = load_sdc_config()
    runs_dir = Path(args.runs_dir or (REPO_ROOT / "runs"))
    script = VENDOR_DIR / "score_runs.py"
    common = cfg.get("common", {})
    workers = resolve_workers(getattr(args, "workers", None), cfg)
    cmd = [
        sys.executable,
        str(script),
        str(runs_dir),
        "--tol",
        str(float(common.get("solver_tolerance", 1.0e-4))),
        "--time-limit",
        str(float(common.get("solver_time_limit_s", 300.0))),
        "--workers",
        str(workers),
    ]
    if args.run_id:
        cmd += ["--run", args.run_id]
    print(f"[score] workers={workers}")
    subprocess.run(cmd, check=False)


def cmd_report(args) -> None:
    cfg = load_sdc_config()
    runs_root = (REPO_ROOT / cfg.get("common", {}).get("out_dir", "runs")).resolve()
    reports_dir = (REPO_ROOT / cfg["paths"]["reports_dir"]).resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        "bare_codegen",
        "sdc_rag",
        "sdc_rag_joint",
        "sdc_evolved",
    ]
    overview_rows = []
    by_type_rows = []
    per_instance_rows = []

    for exp in experiments:
        run_dirs = sorted(runs_root.glob(f"{exp}__*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not run_dirs:
            continue
        run_dir = run_dirs[0]
        scored = run_dir / "scored.csv"
        if not scored.is_file():
            cmd_score(argparse.Namespace(runs_dir=str(runs_root), run_id=run_dir.name))
        if not scored.is_file():
            inst_path = run_dir / "instances.jsonl"
            if inst_path.is_file():
                overview_rows.append({
                    "experiment": exp, "run_id": run_dir.name,
                    "n_instances": sum(1 for _ in open(inst_path)),
                    "accuracy": None, "note": "not scored yet",
                })
            continue
        sdf = pd.read_csv(scored)
        n = len(sdf)
        # Stage observability from instances.jsonl extras
        retry_ok = fb_modeler = fb_ir = uncons = 0
        inst_n = 0
        inst_path = run_dir / "instances.jsonl"
        if inst_path.is_file():
            for line in inst_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                inst_n += 1
                if d.get("extra_modeler_retry_ok"):
                    retry_ok += 1
                fbs = d.get("extra_stage_fallbacks") or []
                if not isinstance(fbs, list):
                    fbs = []
                if "modeler_fallback" in fbs or d.get("extra_modeler_fallback"):
                    fb_modeler += 1
                if "ir_fallback" in fbs or d.get("extra_ir_fallback"):
                    fb_ir += 1
                if d.get("extra_ir_unconstructable"):
                    uncons += 1
        denom = inst_n or n or 1
        correct = int(sdf["correct_optimal"].fillna(False).astype(bool).sum()) if "correct_optimal" in sdf.columns else 0
        overview_rows.append({
            "experiment": exp,
            "run_id": run_dir.name,
            "n_instances": n,
            "n_correct": correct,
            "accuracy": correct / n if n else 0,
            "plan_invalid_rate": sdf.get("plan_invalid", pd.Series([False]*n)).astype(bool).mean() if n else 0,
            "modeler_retry_ok_rate": retry_ok / denom,
            "modeler_fallback_rate": fb_modeler / denom,
            "ir_fallback_rate": fb_ir / denom,
            "ir_unconstructable_rate": uncons / denom,
        })
        if "gold_type" in sdf.columns:
            from sdc.templates import normalize_problem_type as _norm_type
            for gt, gdf in sdf.groupby("gold_type"):
                c = int(gdf["correct_optimal"].fillna(False).astype(bool).sum()) if "correct_optimal" in gdf.columns else 0
                by_type_rows.append({
                    "experiment": exp,
                    "problem_type": gt,
                    "type_family": _norm_type(str(gt)),
                    "n": len(gdf), "n_correct": c,
                    "accuracy": c / len(gdf) if len(gdf) else 0,
                })
        for _, r in sdf.iterrows():
            per_instance_rows.append({
                "experiment": exp,
                "instance_id": r.get("instance_id"),
                "gold_type": r.get("gold_type"),
                "correct_optimal": r.get("correct_optimal"),
                "source": r.get("source", ""),
            })

    # Join benchmark source labels when scored.csv lacks them
    src_map: Dict[Any, Any] = {}
    try:
        bench = load_benchmark(cfg)
        if "source" in bench.columns:
            for i, row in bench.iterrows():
                src_map[int(i)] = row.get("source")
    except Exception:  # noqa: BLE001
        src_map = {}

    ov = pd.DataFrame(overview_rows)
    bt = pd.DataFrame(by_type_rows)
    pi = pd.DataFrame(per_instance_rows)
    if src_map and not pi.empty and "instance_id" in pi.columns:
        def _map_src(row):
            try:
                return src_map.get(int(row["instance_id"]), row.get("source") or "")
            except Exception:  # noqa: BLE001
                return row.get("source") or ""
        pi["source"] = pi.apply(_map_src, axis=1)
        by_source = []
        for (exp, src), g in pi.groupby(["experiment", "source"]):
            c = int(g["correct_optimal"].fillna(False).astype(bool).sum()) if "correct_optimal" in g.columns else 0
            by_source.append({
                "experiment": exp,
                "source": src,
                "n": len(g),
                "n_correct": c,
                "accuracy": c / len(g) if len(g) else 0,
            })
        if by_source:
            pd.DataFrame(by_source).to_csv(reports_dir / "accuracy_by_source.csv", index=False)
    ov.to_csv(reports_dir / "final_overview.csv", index=False)
    bt.to_csv(reports_dir / "accuracy_by_type.csv", index=False)
    pi.to_csv(reports_dir / "per_instance.csv", index=False)

    # RAG metrics on val/test if splits exist
    try:
        splits = load_splits(cfg)
        df = load_benchmark(cfg)
        train_rows = rows_for_split(df, splits, "train")
        rag_cfg = cfg.get("rag", {})
        idx = build_corpus_from_rows(
            train_rows,
            k1=float(rag_cfg.get("bm25_k1", 1.2)),
            b=float(rag_cfg.get("bm25_b", 0.75)),
        )
        retriever = build_hybrid_retriever(train_rows, rag_cfg, repo_root=REPO_ROOT)
        rag_rows = []
        k = int(rag_cfg.get("top_k", 2))
        for split_name in ("val", "test"):
            rows = rows_for_split(df, splits, split_name)
            m = compute_rag_metrics(rows, idx, k=k)
            m["split"] = split_name
            m["mode"] = "legacy_bm25_query"
            rag_rows.append(m)
            # Also report the configured retriever mode (draft-query when agentic)
            use_draft = str(rag_cfg.get("mode", "")).startswith("agentic")
            m2 = compute_retriever_metrics(
                rows, retriever, k=k, use_draft_query=use_draft
            )
            m2["split"] = split_name
            rag_rows.append(m2)
        pd.DataFrame(rag_rows).to_csv(reports_dir / "rag_metrics.csv", index=False)
    except FileNotFoundError:
        pass

    # Evolution report
    evo_path = (REPO_ROOT / cfg["paths"]["evolution_dir"] / "evolution_state.json").resolve()
    if evo_path.is_file():
        (reports_dir / "evolution_report.json").write_text(
            evo_path.read_text(encoding="utf-8"), encoding="utf-8"
        )

    repro = {
        "config_sha256": cfg.get("_config_sha256"),
        "splits_file": cfg["paths"]["splits_file"],
        "model": cfg.get("model_profiles", {}).get("deepseek", {}).get("defaults", {}).get("model"),
        "base_url": cfg.get("model_profiles", {}).get("deepseek", {}).get("base_url"),
        "seed": cfg.get("common", {}).get("seed"),
        "generated_at": datetime.now().isoformat(),
    }
    (reports_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    md_lines = ["# SDC Experiment Report\n"]
    if not ov.empty:
        md_lines.append("| " + " | ".join(ov.columns) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(ov.columns)) + " |")
        for _, r in ov.iterrows():
            md_lines.append("| " + " | ".join(str(r[c]) for c in ov.columns) + " |")
    else:
        md_lines.append("(no runs)\n")
    (reports_dir / "final_overview.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Ablation: separated vs joint plan/modeler
    try:
        abl_rows = []
        for exp in ("sdc_rag", "sdc_rag_joint"):
            for r in overview_rows:
                if r.get("experiment") == exp:
                    abl_rows.append(r)
        if abl_rows:
            pd.DataFrame(abl_rows).to_csv(
                reports_dir / "ablation_planner_modeler.csv", index=False
            )
    except Exception:  # noqa: BLE001
        pass

    print(f"Reports written to {reports_dir}")


def cmd_rag_survey(args) -> None:
    """Offline RAG quality survey (+ optional LLM Judge)."""
    from sdc.rag_eval import (
        aggregate_judge,
        judge_retrieval,
        survey_retrieval,
    )

    cfg = load_sdc_config()
    df = load_benchmark(cfg)
    splits = load_splits(cfg)
    train_rows = rows_for_split(df, splits, "train")
    split_name = args.split
    query_rows = rows_for_split(df, splits, split_name)
    if args.limit:
        query_rows = query_rows[: args.limit]

    modes = [m.strip() for m in (args.modes or "").split(",") if m.strip()] or None
    rag_cfg = cfg.get("rag", {})
    reports_dir = (REPO_ROOT / cfg["paths"]["reports_dir"]).resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = survey_retrieval(
        train_rows, query_rows, rag_cfg,
        split=split_name, modes=modes, repo_root=REPO_ROOT,
    )
    out_csv = reports_dir / "rag_survey.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)")

    if args.judge:
        ecfg = build_exp_config(cfg, method="rag_survey")
        runner = _build_runner(cfg, ecfg, dry_run=args.dry_run)
        mode = (modes[0] if modes else rag_cfg.get("mode", "agentic_hybrid_rerank"))
        workers = resolve_workers(getattr(args, "workers", None), cfg)
        print(f"[rag-survey] judge workers={workers}")
        judged = judge_retrieval(
            runner, train_rows, query_rows, rag_cfg,
            split=split_name, mode=str(mode),
            filter_by_type=not args.no_type_filter,
            prompt=cfg.get("prompts", {}).get("rag_judge", ""),
            limit=args.limit,
            repo_root=REPO_ROOT,
            workers=workers,
        )
        judge_path = reports_dir / "rag_judge.jsonl"
        judge_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in judged) + "\n",
            encoding="utf-8",
        )
        agg = aggregate_judge(judged)
        (reports_dir / "rag_judge_summary.json").write_text(
            json.dumps(agg, indent=2), encoding="utf-8"
        )
        print(f"Wrote {judge_path}; summary={agg}")


EXPERIMENT_CHOICES = [
    "bare_codegen",
    "sdc_rag_joint",
    "sdc_rag",
    "sdc_evolved",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="SDC experiment runner")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("split", help="Generate splits.json")

    p_pre = sub.add_parser("preflight", help="Check environment")
    p_pre.add_argument("--allow-missing-key", action="store_true")
    p_pre.add_argument("--check-ir", action="store_true", help="Verify IR codegen causal gate")

    p_run = sub.add_parser("run", help="Run one experiment")
    p_run.add_argument("--experiment", required=True, choices=EXPERIMENT_CHOICES)
    p_run.add_argument("--split", default="test", choices=["train", "val", "test"])
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument(
        "--workers", type=int, default=None,
        help="Instance concurrency (default: common.max_workers / SDC_MAX_WORKERS)",
    )

    p_dr = sub.add_parser("dry-run", help="Mock LLM pipeline")
    p_dr.add_argument("--experiment", default=None)
    p_dr.add_argument("--split", default="test")
    p_dr.add_argument("--limit", type=int, default=5)
    p_dr.add_argument("--workers", type=int, default=None)

    p_sm = sub.add_parser("smoke", help="One instance per type")
    p_sm.add_argument("--dry-run", action="store_true", default=True)
    p_sm.add_argument("--live", action="store_true", help="Use real API")
    p_sm.add_argument("--workers", type=int, default=None)

    p_ev = sub.add_parser("evolve", help="GEPA + GP-EI Bayesian opt on Val")
    p_ev.add_argument("--limit", type=int, default=None)
    p_ev.add_argument("--dry-run", action="store_true")
    p_ev.add_argument("--workers", type=int, default=None)

    p_sc = sub.add_parser("score", help="Score runs with Gurobi")
    p_sc.add_argument("--runs-dir", default=None)
    p_sc.add_argument("--run-id", default=None)
    p_sc.add_argument("--workers", type=int, default=None)

    sub.add_parser("report", help="Aggregate reports")

    p_rag = sub.add_parser("rag-survey", help="RAG quality survey (+ optional Judge)")
    p_rag.add_argument("--split", default="val", choices=["train", "val", "test"])
    p_rag.add_argument("--modes", default="", help="Comma-separated rag modes")
    p_rag.add_argument("--judge", action="store_true")
    p_rag.add_argument("--no-type-filter", action="store_true")
    p_rag.add_argument("--limit", type=int, default=None)
    p_rag.add_argument("--dry-run", action="store_true")
    p_rag.add_argument("--workers", type=int, default=None)

    args = parser.parse_args()
    if args.command == "smoke" and args.live:
        args.dry_run = False

    dispatch = {
        "split": cmd_split,
        "preflight": cmd_preflight,
        "run": cmd_run,
        "dry-run": cmd_dry_run,
        "smoke": cmd_smoke,
        "evolve": cmd_evolve,
        "score": cmd_score,
        "report": cmd_report,
        "rag-survey": cmd_rag_survey,
    }
    fn = dispatch[args.command]
    rc = fn(args)
    if rc is not None and rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()