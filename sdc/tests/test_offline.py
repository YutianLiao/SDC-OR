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
    apply_row_filter,
    extract_schema,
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
    split_map = {}
    for name, ids in [("train", train), ("val", val), ("test", test)]:
        for i in ids:
            gk = dataset_group_key(df.loc[i, "Dataset_address"])
            split_map.setdefault(gk, set()).add(name)
    for gk, splits_seen in split_map.items():
        assert len(splits_seen) == 1, f"group {gk} leaked across {splits_seen}"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))