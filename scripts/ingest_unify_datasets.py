#!/usr/bin/env python3
"""DEPRECATED: rule-based LSOR ingest. Use scripts/llm_unify_ingest.py instead.

  python scripts/llm_unify_ingest.py --source lsor --resume
  python scripts/llm_unify_ingest.py --source industryor --resume
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sdc.ir_codegen import default_model_ir, normalize_model_ir, verify_model_ir  # noqa: E402
from sdc.pipeline import (  # noqa: E402
    _others_ir_from_plan,
    parse_label_model,
    parse_dataset_paths,
    strip_problem_type,
    verify_data_plan,
    extract_schema,
)
from sdc.structure_fields import render_structure_fields  # noqa: E402
from sdc.templates import normalize_problem_type  # noqa: E402

UNIFIED_ROOT = REPO / "Test_Dataset" / "unified"
RAW_ROOT = REPO / "_raw"
LSOR_SRC = REPO / "Test_Dataset" / "Large-scale-or" / "Large-scale-or-101.csv"


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", s.strip())[:80]


def _label_to_unified(raw: str, ptype_hint: str) -> tuple[dict | None, dict | None]:
    parsed = parse_label_model(raw)
    if not parsed:
        return None, None
    plan = strip_problem_type(parsed.get("data_plan") or {})
    family = normalize_problem_type(ptype_hint)
    spec = parsed.get("model_spec")
    if parsed.get("model_ir"):
        ir = parsed["model_ir"]
    elif family in ("NRM", "TP", "RA", "AP", "FLP"):
        ir = normalize_model_ir(spec, ptype_hint) if spec else default_model_ir(family)
        ok_i, _ = verify_model_ir(plan, ir)
        if not ok_i:
            ir = default_model_ir(family)
    else:
        ir, _ = _others_ir_from_plan(plan)
        if spec:
            ir = normalize_model_ir(spec, ptype_hint)
            ok_i, _ = verify_model_ir(plan, ir)
            if not ok_i:
                ir, _ = _others_ir_from_plan(plan)
    return plan, ir


def ingest_lsor(*, copy_data: bool = True) -> pd.DataFrame:
    if not LSOR_SRC.is_file():
        raise FileNotFoundError(f"LSOR benchmark missing: {LSOR_SRC}")
    df = pd.read_csv(LSOR_SRC)
    rows = []
    failed = []
    UNIFIED_ROOT.mkdir(parents=True, exist_ok=True)
    data_root = UNIFIED_ROOT / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    for idx, row in df.iterrows():
        iid = f"lsor_{idx:04d}"
        ptype = normalize_problem_type(str(row.get("Problem Type", "Others")))
        plan, ir = _label_to_unified(str(row.get("Label-model", "")), ptype)
        if plan is None or ir is None:
            failed.append({"instance_id": iid, "error": "label_parse_failed"})
            continue

        inst_dir = data_root / iid
        inst_dir.mkdir(parents=True, exist_ok=True)
        paths = parse_dataset_paths(str(row.get("Dataset_address", "")))
        new_paths: list[str] = []
        for p in paths:
            src = (REPO / p).resolve()
            if not src.is_file():
                failed.append({"instance_id": iid, "error": f"missing_csv:{p}"})
                break
            dest_name = Path(p).name
            dest = inst_dir / dest_name
            if copy_data:
                if not dest.is_file():
                    shutil.copy2(src, dest)
            rel = f"Test_Dataset/unified/data/{iid}/{dest_name}"
            new_paths.append(rel)
        else:
            addr = "\n".join(new_paths)
            schema = extract_schema(addr, REPO)
            ok_p, p_errs = verify_data_plan(schema, plan)
            ok_i, i_errs = verify_model_ir(plan, ir)
            if not ok_p or not ok_i:
                failed.append({
                    "instance_id": iid,
                    "plan_errors": p_errs,
                    "ir_errors": i_errs,
                })
                continue
            sdoc = render_structure_fields(str(row.get("Query", "")), plan, ir)
            label_model = json.dumps(
                {"data_plan": plan, "model_ir": ir},
                ensure_ascii=False,
            )
            rows.append({
                "instance_id": iid,
                "source": "lsor",
                "Query": row.get("Query"),
                "Dataset_address": addr,
                "Label-objective": row.get("Label-objective"),
                "Label-model": label_model,
                "structure_doc": json.dumps(sdoc, ensure_ascii=False),
            })

    out_path = UNIFIED_ROOT / "benchmark.csv"
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    fail_path = UNIFIED_ROOT / "failed.jsonl"
    if failed:
        with fail_path.open("w", encoding="utf-8") as f:
            for rec in failed:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[lsor] wrote {len(rows)} instances → {out_path}")
    if failed:
        print(f"[lsor] {len(failed)} failures → {fail_path}")
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser(description="[DEPRECATED] Use llm_unify_ingest.py")
    ap.add_argument("--source", choices=("lsor",), default="lsor")
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()
    print("Use: python scripts/llm_unify_ingest.py --source lsor|industryor --resume")
    if args.source == "lsor":
        ingest_lsor(copy_data=not args.no_copy)


if __name__ == "__main__":
    main()
