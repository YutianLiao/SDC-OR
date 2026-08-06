#!/usr/bin/env python3
"""LLM-driven ingest → unified benchmark contract (no rule-based label migration).

Sources:
  - lsor        : Test_Dataset/Large-scale-or/Large-scale-or-101.csv
  - industryor  : IndustryOR.json (repo root)

Each instance: one LLM call → {csv_files, data_plan, model_ir} → verify → write unified row.

Usage examples at bottom of file / see README ingest section.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "vendor"))

from sdc.ir_codegen import verify_model_ir  # noqa: E402
from sdc.parallel import map_parallel, resolve_workers  # noqa: E402
from sdc.pipeline import (  # noqa: E402
    LLMRunner,
    extract_json_block,
    extract_schema,
    normalize_ingest_output,
    parse_dataset_paths,
    strip_problem_type,
    verify_data_plan,
)
from sdc.structure_fields import render_structure_fields  # noqa: E402
from sdc.run import load_sdc_config  # noqa: E402

UNIFIED = REPO / "Test_Dataset" / "unified"
LSOR_CSV = REPO / "Test_Dataset" / "Large-scale-or" / "Large-scale-or-101.csv"
INDUSTRYOR_JSON = REPO / "IndustryOR.json"
CHECKPOINT = UNIFIED / "llm_ingest_checkpoint.jsonl"
_CHECKPOINT_LOCK = threading.Lock()

INGEST_SYSTEM = """You convert OR benchmark instances into a unified schema-driven contract.

Output STRICT JSON only (no markdown outside JSON) with keys:
  csv_files: list of {name, columns, rows} — tables extracted from the problem.
    - name: short snake_case filename ending in .csv
    - columns: list of column name strings
    - rows: list of rows; each row is a list of string/number/bool cell values
    - Every numeric value in tables MUST be traceable to the source question (no invented data)
  data_plan: {tables[{file_index, role}], bindings{name:{file_index, column}}, row_filter|null}
    - NO problem_type field
  model_ir: {sense, variables[{name,vtype,...}], objective{coeff_binding}, constraints[{recipe,...}]}
    - sense MUST be exactly "minimize" or "maximize" (not min/max)
    - vtype: CONTINUOUS | INTEGER | BINARY
    - recipes ONLY: per_index_ub, weighted_sum_le, weighted_sum_ge, sum_le, sum_eq,
      cardinality_eq, shift_cover_ge, transport_demand_ge, transport_supply_le,
      assign_row_le, assign_col_eq, facility_demand_ge, facility_link
    - weighted_sum_le/ge MUST include weight_binding as a STRING key from data_plan.bindings
      (e.g. "resource_use", "weight") — never inline {file_index,column} objects
    - sum_eq/cardinality_eq MUST include limit_value OR limit_binding
    - shift_cover_ge MUST include demand_binding AND cover_binding (string keys)

Rules:
- Bindings must reference real column names in csv_files.
- row_filter must be null or an object {column, op, value}; never a string.
- For LSOR: use provided CSV schema + legacy label as hints; fix model_spec.expr → closed-set recipes.
- For IndustryOR: extract ALL tables from markdown/LaTeX in the question into csv_files.
- Never paste huge matrices inline if they can be represented compactly; but rows must be complete enough to solve.
- objective.coeff_binding and constraint *binding fields must exist in data_plan.bindings.
"""


def _load_checkpoint() -> Dict[str, dict]:
    done: Dict[str, dict] = {}
    if CHECKPOINT.is_file():
        for line in CHECKPOINT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done[rec["instance_id"]] = rec
    return done


def _append_checkpoint(rec: dict) -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with _CHECKPOINT_LOCK:
        with CHECKPOINT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _make_runner(cfg: dict, *, dry_run: bool) -> LLMRunner:
    if dry_run:
        return LLMRunner(cfg=None, dry_run=True, prompts=cfg.get("prompts", {}))
    import uuid

    from sdc.run import PKG_DIR, REPO_ROOT, VENDOR_DIR  # noqa: WPS433
    import leanopt_exp as lx  # noqa: WPS433
    import yaml  # noqa: WPS433

    exp_path = VENDOR_DIR / "exp_config_base.yaml"
    base = yaml.safe_load(exp_path.read_text(encoding="utf-8")) or {}
    profile = "deepseek"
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
        roles = {"data_planner": {}, "modeler": {}, "bare": {}}
    profiles[profile] = {"defaults": defaults, "roles": roles}
    merged = {"common": common, "model_profiles": profiles}
    tmp = PKG_DIR / f"_ingest_exp_{uuid.uuid4().hex[:12]}.yaml"
    try:
        tmp.write_text(yaml.dump(merged, allow_unicode=True), encoding="utf-8")
        ecfg = lx.load_config(tmp, model_profile=profile, method="ingest_unify", dataset="SDC-OR")
        out_rel = cfg.get("common", {}).get("out_dir", "runs")
        ecfg.out_dir = str((REPO_ROOT / out_rel).resolve())
        return LLMRunner(cfg=ecfg, dry_run=False, prompts=cfg.get("prompts", {}))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _write_csvs(inst_dir: Path, csv_files: List[dict]) -> List[str]:
    rel_paths: List[str] = []
    inst_dir.mkdir(parents=True, exist_ok=True)
    for i, cf in enumerate(csv_files):
        name = str(cf.get("name") or f"table_{i}.csv")
        if not name.endswith(".csv"):
            name += ".csv"
        cols = cf.get("columns") or []
        rows = cf.get("rows") or []
        df = pd.DataFrame(rows, columns=cols if cols else None)
        dest = inst_dir / name
        df.to_csv(dest, index=False, encoding="utf-8")
        rel_paths.append(f"Test_Dataset/unified/data/{inst_dir.name}/{name}")
    return rel_paths


def _verify_and_pack(
    *,
    instance_id: str,
    source: str,
    query: str,
    label_objective: Any,
    blob: dict,
    repo_root: Path,
) -> tuple[Optional[dict], List[str]]:
    errors: List[str] = []
    csv_files = blob.get("csv_files") or []
    if not csv_files:
        errors.append("csv_files empty")
        return None, errors

    inst_dir = UNIFIED / "data" / instance_id
    addr_lines = _write_csvs(inst_dir, csv_files)
    dataset_address = "\n".join(addr_lines)
    schema = extract_schema(dataset_address, repo_root)

    blob = normalize_ingest_output(blob)
    plan = strip_problem_type(blob.get("data_plan") or {})
    ir = blob.get("model_ir") or {}
    if not plan.get("tables") or not plan.get("bindings"):
        errors.append("data_plan missing tables/bindings")
    if not ir.get("objective") or not ir.get("variables"):
        errors.append("model_ir incomplete")

    ok_p, p_errs = verify_data_plan(schema, plan)
    ok_i, i_errs = verify_model_ir(plan, ir)
    if not ok_p:
        errors.extend(p_errs)
    if not ok_i:
        errors.extend(i_errs)
    if errors:
        return None, errors

    sdoc = render_structure_fields(query, plan, ir)
    label_model = json.dumps({"data_plan": plan, "model_ir": ir}, ensure_ascii=False)
    row = {
        "instance_id": instance_id,
        "source": source,
        "Query": query,
        "Dataset_address": dataset_address,
        "Label-objective": label_objective,
        "Label-model": label_model,
        "structure_doc": json.dumps(sdoc, ensure_ascii=False),
    }
    return row, []


def _verify_plan_ir(
    schema: dict,
    blob: dict,
) -> tuple[bool, list[str], dict]:
    blob = normalize_ingest_output(blob)
    plan = strip_problem_type(blob.get("data_plan") or {})
    ir = blob.get("model_ir") or {}
    ok_p, p_errs = verify_data_plan(schema, plan)
    ok_i, i_errs = verify_model_ir(plan, ir)
    errs = (p_errs or []) + (i_errs or [])
    return ok_p and ok_i, errs, blob


def _call_llm_with_retry(
    runner: LLMRunner,
    user: str,
    schema: dict,
    *,
    dry_run: bool,
    retries: int = 1,
) -> tuple[dict, list[str]]:
    blob = normalize_ingest_output(_call_llm(runner, user, dry_run=dry_run))
    ok, errs, blob = _verify_plan_ir(schema, blob)
    if ok or dry_run or retries <= 0:
        return blob, errs if not ok else []
    repair_user = (
        f"{user}\n\n"
        f"Your previous JSON failed validation:\n{json.dumps(errs, ensure_ascii=False)}\n"
        f"Fix ALL issues and output STRICT JSON only (same top-level keys)."
    )
    blob = normalize_ingest_output(_call_llm(runner, repair_user, dry_run=dry_run))
    _, errs2, blob = _verify_plan_ir(schema, blob)
    return blob, errs2


def _call_llm(
    runner: LLMRunner,
    user: str,
    *,
    dry_run: bool,
) -> dict:
    if dry_run:
        return {
            "csv_files": [{
                "name": "main.csv",
                "columns": ["col_a", "col_b"],
                "rows": [[1, 2], [3, 4]],
            }],
            "data_plan": {
                "tables": [{"file_index": 0, "role": "main"}],
                "bindings": {
                    "obj_coeff": {"file_index": 0, "column": "col_a"},
                    "demand_ub": {"file_index": 0, "column": "col_b"},
                },
            },
            "model_ir": {
                "sense": "maximize",
                "variables": [{"name": "x", "vtype": "CONTINUOUS", "lb": 0}],
                "objective": {"coeff_binding": "obj_coeff"},
                "constraints": [{"recipe": "per_index_ub", "ub_binding": "demand_ub"}],
            },
        }
    text, _rec = runner.invoke("data_planner", INGEST_SYSTEM, user, stage="ingest_unify")
    return extract_json_block(text)


def _process_lsor_item(
    payload: Tuple[dict, bool, dict, int],
) -> dict:
    """Process one LSOR row; returns checkpoint record."""
    row, dry_run, cfg, retries = payload
    idx = int(row["_idx"])
    iid = f"lsor_{idx:04d}"
    runner = _make_runner(cfg, dry_run=dry_run)
    query = str(row.get("Query", ""))
    legacy = str(row.get("Label-model", ""))
    paths = parse_dataset_paths(str(row.get("Dataset_address", "")))
    schema = extract_schema(str(row.get("Dataset_address", "")), REPO)
    user = (
        f"Source: lsor\n"
        f"instance_id: {iid}\n"
        f"Label-objective (gold): {row.get('Label-objective')}\n\n"
        f"Query:\n{query}\n\n"
        f"Existing CSV paths (reuse these files — do NOT duplicate data in csv_files unless fixing schema):\n"
        f"{chr(10).join(paths)}\n\n"
        f"CSV Schema (authoritative columns):\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)[:12000]}\n\n"
        f"Legacy label-model (hint only — convert model_spec.expr → closed-set recipes):\n"
        f"{legacy[:8000]}\n\n"
        f"For lsor: csv_files may be empty [] IF existing paths are correct; "
        f"still output data_plan/model_ir matching the schema columns."
    )
    t0 = time.perf_counter()
    try:
        addr = "\n".join(paths)
        blob, errs = _call_llm_with_retry(
            runner, user, schema, dry_run=dry_run, retries=retries,
        )
        if not errs:
            plan = strip_problem_type(blob.get("data_plan") or {})
            ir = blob.get("model_ir") or {}
            sdoc = render_structure_fields(query, plan, ir)
            pack = {
                "instance_id": iid,
                "source": "lsor",
                "Query": query,
                "Dataset_address": addr,
                "Label-objective": row.get("Label-objective"),
                "Label-model": json.dumps({"data_plan": plan, "model_ir": ir}, ensure_ascii=False),
                "structure_doc": json.dumps(sdoc, ensure_ascii=False),
            }
            rec = {
                "instance_id": iid,
                "status": "ok",
                "row": pack,
                "latency_s": round(time.perf_counter() - t0, 2),
            }
            _append_checkpoint(rec)
            return rec

        if blob.get("csv_files"):
            pack, pack_errs = _verify_and_pack(
                instance_id=iid,
                source="lsor",
                query=query,
                label_objective=row.get("Label-objective"),
                blob=blob,
                repo_root=REPO,
            )
            if pack:
                rec = {
                    "instance_id": iid,
                    "status": "ok",
                    "row": pack,
                    "latency_s": round(time.perf_counter() - t0, 2),
                }
                _append_checkpoint(rec)
                return rec
            errs = pack_errs

        rec = {"instance_id": iid, "status": "fail", "errors": errs, "raw": blob}
        _append_checkpoint(rec)
        return rec
    except Exception as e:  # noqa: BLE001
        rec = {"instance_id": iid, "status": "error", "error": str(e)}
        _append_checkpoint(rec)
        return rec


def _process_industryor_item(
    payload: Tuple[dict, bool, dict, int],
) -> dict:
    item, dry_run, cfg, retries = payload
    oid = int(item.get("id", 0))
    iid = f"industryor_{oid:04d}"
    runner = _make_runner(cfg, dry_run=dry_run)
    query = str(item.get("en_question", ""))
    gold = item.get("en_answer")
    user = (
        f"Source: industryor\n"
        f"instance_id: {iid}\n"
        f"Label-objective (gold): {gold}\n"
        f"difficulty: {item.get('difficulty')}\n\n"
        f"Query:\n{query}\n\n"
        f"Extract all tabular data from the question into csv_files. "
        f"Then output data_plan + model_ir for schema-driven Gurobi codegen."
    )
    t0 = time.perf_counter()
    try:
        blob = normalize_ingest_output(_call_llm(runner, user, dry_run=dry_run))
        pack, errs = _verify_and_pack(
            instance_id=iid,
            source="industryor",
            query=query,
            label_objective=gold,
            blob=blob,
            repo_root=REPO,
        )
        if not pack and errs and retries > 0 and not dry_run:
            repair_user = (
                f"{user}\n\n"
                f"Your previous JSON failed validation:\n{json.dumps(errs, ensure_ascii=False)}\n"
                f"Fix ALL issues and output STRICT JSON only (same top-level keys)."
            )
            blob = normalize_ingest_output(_call_llm(runner, repair_user, dry_run=dry_run))
            pack, errs = _verify_and_pack(
                instance_id=iid,
                source="industryor",
                query=query,
                label_objective=gold,
                blob=blob,
                repo_root=REPO,
            )
        if pack:
            rec = {"instance_id": iid, "status": "ok", "row": pack, "latency_s": round(time.perf_counter() - t0, 2)}
        else:
            rec = {"instance_id": iid, "status": "fail", "errors": errs}
        _append_checkpoint(rec)
        return rec
    except Exception as e:  # noqa: BLE001
        rec = {"instance_id": iid, "status": "error", "error": str(e)}
        _append_checkpoint(rec)
        return rec


def _log_results(records: List[dict]) -> None:
    ok = sum(1 for r in records if r.get("status") == "ok")
    fail = sum(1 for r in records if r.get("status") == "fail")
    err = sum(1 for r in records if r.get("status") == "error")
    for rec in records:
        iid = rec.get("instance_id")
        st = rec.get("status")
        if st == "ok":
            print(f"[ok] {iid} {rec.get('latency_s', '?')}s")
        elif st == "fail":
            print(f"[fail] {iid}: {(rec.get('errors') or [])[:2]}")
        else:
            print(f"[error] {iid}: {rec.get('error')}")
    print(f"batch done: ok={ok} fail={fail} error={err}")


def _count_pending(source: str, *, limit: Optional[int]) -> int:
    """How many instances are not yet ok in checkpoint."""
    done = _load_checkpoint()
    n = 0
    if source in ("lsor", "both") and LSOR_CSV.is_file():
        df = pd.read_csv(LSOR_CSV)
        for idx in range(len(df)):
            if limit is not None and idx >= limit:
                break
            iid = f"lsor_{idx:04d}"
            if done.get(iid, {}).get("status") != "ok":
                n += 1
    if source in ("industryor", "both") and INDUSTRYOR_JSON.is_file():
        items = json.loads(INDUSTRYOR_JSON.read_text(encoding="utf-8"))
        for item in items:
            oid = int(item.get("id", 0))
            if limit is not None and oid > limit:
                break
            iid = f"industryor_{oid:04d}"
            if done.get(iid, {}).get("status") != "ok":
                n += 1
    return n


def _checkpoint_totals(source: str, *, limit: Optional[int]) -> tuple[int, int, int, int]:
    """Return (total, ok, fail, error) for selected sources."""
    done = _load_checkpoint()
    ids: List[str] = []
    if source in ("lsor", "both") and LSOR_CSV.is_file():
        df = pd.read_csv(LSOR_CSV)
        for idx in range(len(df)):
            if limit is not None and idx >= limit:
                break
            ids.append(f"lsor_{idx:04d}")
    if source in ("industryor", "both") and INDUSTRYOR_JSON.is_file():
        for item in json.loads(INDUSTRYOR_JSON.read_text(encoding="utf-8")):
            oid = int(item.get("id", 0))
            if limit is not None and oid > limit:
                break
            ids.append(f"industryor_{oid:04d}")
    ok = fail = err = 0
    for iid in ids:
        st = done.get(iid, {}).get("status")
        if st == "ok":
            ok += 1
        elif st == "fail":
            fail += 1
        elif st == "error":
            err += 1
    return len(ids), ok, fail, err


def ingest_lsor(
    cfg: dict,
    *,
    limit: Optional[int],
    dry_run: bool,
    resume: bool,
    workers: int,
    retries: int,
) -> None:
    if not LSOR_CSV.is_file():
        raise FileNotFoundError(LSOR_CSV)
    df = pd.read_csv(LSOR_CSV)
    done = _load_checkpoint() if resume else {}

    pending: List[dict] = []
    for idx, row in df.iterrows():
        if limit is not None and idx >= limit:
            break
        iid = f"lsor_{idx:04d}"
        if iid in done and done[iid].get("status") == "ok":
            print(f"[skip] {iid} already ok")
            continue
        d = row.to_dict()
        d["_idx"] = int(idx)
        pending.append(d)

    if not pending:
        print("[lsor] nothing to do")
        return

    print(f"[lsor] workers={workers} pending={len(pending)}")
    payloads = [(d, dry_run, cfg, retries) for d in pending]
    records = map_parallel(_process_lsor_item, payloads, workers=workers)
    _log_results(records)


def ingest_industryor(
    cfg: dict,
    *,
    limit: Optional[int],
    dry_run: bool,
    resume: bool,
    workers: int,
    retries: int,
) -> None:
    if not INDUSTRYOR_JSON.is_file():
        raise FileNotFoundError(INDUSTRYOR_JSON)
    items = json.loads(INDUSTRYOR_JSON.read_text(encoding="utf-8"))
    done = _load_checkpoint() if resume else {}

    pending: List[dict] = []
    for item in items:
        oid = int(item.get("id", 0))
        if limit is not None and oid > limit:
            break
        iid = f"industryor_{oid:04d}"
        if iid in done and done[iid].get("status") == "ok":
            print(f"[skip] {iid} already ok")
            continue
        pending.append(item)

    if not pending:
        print("[industryor] nothing to do")
        return

    print(f"[industryor] workers={workers} pending={len(pending)}")
    payloads = [(it, dry_run, cfg, retries) for it in pending]
    records = map_parallel(_process_industryor_item, payloads, workers=workers)
    _log_results(records)


def run_ingest(
    cfg: dict,
    *,
    source: str,
    limit: Optional[int],
    dry_run: bool,
    resume: bool,
    workers: int,
    retries: int,
) -> None:
    if source in ("lsor", "both"):
        ingest_lsor(
            cfg,
            limit=limit,
            dry_run=dry_run,
            resume=resume,
            workers=workers,
            retries=retries,
        )
    if source in ("industryor", "both"):
        ingest_industryor(
            cfg,
            limit=limit,
            dry_run=dry_run,
            resume=resume,
            workers=workers,
            retries=retries,
        )


def merge_benchmark(*, source_filter: Optional[str] = None) -> None:
    """Merge checkpoint ok rows → benchmark.csv (optionally filter source)."""
    done = _load_checkpoint()
    rows = []
    for rec in done.values():
        if rec.get("status") != "ok":
            continue
        row = rec.get("row")
        if not row:
            continue
        if source_filter and row.get("source") != source_filter:
            continue
        rows.append(row)
    if not rows:
        print("No ok rows in checkpoint.")
        return
    rows.sort(key=lambda r: str(r.get("instance_id")))
    out = UNIFIED / "benchmark.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    n_lsor = sum(1 for r in rows if r.get("source") == "lsor")
    n_ind = sum(1 for r in rows if r.get("source") == "industryor")
    print(f"Wrote {out} — total={len(rows)} (lsor={n_lsor}, industryor={n_ind})")


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM ingest → unified benchmark")
    ap.add_argument("--source", choices=("lsor", "industryor", "both", "merge"), required=True)
    ap.add_argument("--limit", type=int, default=None, help="Max index/id to process")
    ap.add_argument("--dry-run", action="store_true", help="Mock LLM (no API)")
    ap.add_argument("--resume", action="store_true", help="Skip instance_id already ok in checkpoint")
    ap.add_argument(
        "--loop",
        action="store_true",
        help="Retry fail/error instances until all ok or --max-rounds (implies --resume)",
    )
    ap.add_argument(
        "--max-rounds",
        type=int,
        default=10,
        help="Max rounds when --loop (default: 10)",
    )
    ap.add_argument("--workers", type=int, default=None, help="Parallel LLM calls (default: config common.max_workers=8)")
    ap.add_argument("--retries", type=int, default=1, help="Validation-repair LLM retries per instance (default: 1)")
    ap.add_argument("--profile", default="deepseek")
    args = ap.parse_args()

    if args.source == "merge":
        merge_benchmark()
        return

    cfg = load_sdc_config()
    workers = resolve_workers(args.workers, cfg)
    resume = args.resume or args.loop

    if args.loop:
        for rnd in range(1, args.max_rounds + 1):
            pending = _count_pending(args.source, limit=args.limit)
            total, ok, fail, err = _checkpoint_totals(args.source, limit=args.limit)
            print(
                f"\n========== loop round {rnd}/{args.max_rounds} "
                f"(ok={ok}/{total}, pending={pending}) =========="
            )
            if pending == 0:
                print("All instances ok.")
                break
            run_ingest(
                cfg,
                source=args.source,
                limit=args.limit,
                dry_run=args.dry_run,
                resume=resume,
                workers=workers,
                retries=args.retries,
            )
            _, ok2, fail2, err2 = _checkpoint_totals(args.source, limit=args.limit)
            print(f"round {rnd} summary: ok={ok2} fail={fail2} error={err2}")
            if _count_pending(args.source, limit=args.limit) == 0:
                print("All instances ok.")
                break
        else:
            left = _count_pending(args.source, limit=args.limit)
            print(f"Stopped after {args.max_rounds} rounds — {left} still pending.")
    else:
        run_ingest(
            cfg,
            source=args.source,
            limit=args.limit,
            dry_run=args.dry_run,
            resume=resume,
            workers=workers,
            retries=args.retries,
        )

    merge_benchmark()


if __name__ == "__main__":
    main()
