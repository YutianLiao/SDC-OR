"""SDC pipeline: schema, BM25 RAG, planner, verifier, modeler, codegen."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .templates import (
    DATA_PLAN_SCHEMA,
    MODEL_SPEC_SCHEMA,
    default_model_spec,
    example_data_plan,
    normalize_problem_type,
    render_code,
    stub_gurobi_code,
    validate_json_schema,
)
from .ir_codegen import (
    normalize_model_ir,
    unconsumed_model_spec_fields,
    verify_model_ir,
    default_model_ir,
)

# Paths

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def resolve_repo_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return (REPO_ROOT / rel).resolve()


# Schema extraction


def parse_dataset_paths(dataset_address: str) -> List[str]:
    parts = re.split(r"[\s\n]+", str(dataset_address).strip())
    return [p.strip() for p in parts if p.strip()]


def extract_schema(dataset_address: str, repo_root: Path | None = None) -> dict:
    """Read path/columns/dtypes/n_rows/head(3) — no full numeric table in prompt."""
    root = repo_root or REPO_ROOT
    files = []
    for rel in parse_dataset_paths(dataset_address):
        path = resolve_repo_path(rel) if not Path(rel).is_absolute() else Path(rel)
        if not path.is_file():
            alt = root / rel
            path = alt if alt.is_file() else path
        entry: dict[str, Any] = {
            "path": str(rel).replace("\\", "/"),
            "abs_path": str(path),
            "columns": [],
            "n_rows": 0,
            "dtypes": {},
            "sample": [],
            "error": None,
        }
        try:
            try:
                df_head = pd.read_csv(path, nrows=10, encoding="utf-8", low_memory=False)
            except UnicodeDecodeError:
                df_head = pd.read_csv(path, nrows=10, encoding="gbk", low_memory=False)
            try:
                n_rows = sum(1 for _ in open(path, encoding="utf-8", errors="ignore")) - 1
            except OSError:
                n_rows = len(df_head)
            entry["columns"] = list(df_head.columns)
            entry["dtypes"] = {c: str(df_head[c].dtype) for c in df_head.columns}
            entry["n_rows"] = max(n_rows, 0)
            sample = df_head.head(3)
            entry["sample"] = [
                {k: (None if pd.isna(v) else str(v)[:80]) for k, v in row.items()}
                for row in sample.to_dict(orient="records")
            ]
        except Exception as e:  # noqa: BLE001
            entry["error"] = str(e)
        files.append(entry)
    return {"files": files}


def schema_to_prompt(schema: dict) -> str:
    lines = []
    for i, f in enumerate(schema.get("files", [])):
        lines.append(f"File {i}: {f.get('path')}")
        if f.get("error"):
            lines.append(f"  ERROR: {f['error']}")
            continue
        lines.append(f"  columns: {f.get('columns')}")
        lines.append(f"  dtypes: {f.get('dtypes')}")
        lines.append(f"  n_rows: {f.get('n_rows')}")
        if f.get("sample"):
            lines.append(f"  head(3): {json.dumps(f['sample'], ensure_ascii=False)}")
    return "\n".join(lines)


# BM25 (no external dependency)


def _tokenize(text: str) -> List[str]:
    """NLTK word_tokenize + lower + stopword removal; regex fallback."""
    try:
        import nltk  # noqa: WPS433

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords  # noqa: WPS433
        from nltk.tokenize import word_tokenize  # noqa: WPS433

        sw = set(stopwords.words("english"))
        toks = []
        for t in word_tokenize(text.lower()):
            if not t or t in sw:
                continue
            if re.search(r"[a-z0-9_\u4e00-\u9fff]", t):
                toks.append(t)
        return toks
    except Exception:  # noqa: BLE001
        return re.findall(r"[a-zA-Z0-9_\u4e00-\u9fff]+", text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[List[str]] = []
        self.meta: List[dict] = []
        self.df: Counter = Counter()
        self.avgdl = 0.0
        self._idf: dict[str, float] = {}

    def add(self, text: str, meta: dict) -> None:
        toks = _tokenize(text)
        self.docs.append(toks)
        self.meta.append(meta)
        self.df.update(set(toks))

    def build(self) -> None:
        n = len(self.docs)
        if n == 0:
            return
        self.avgdl = sum(len(d) for d in self.docs) / n
        self._idf = {
            t: math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            for t in self.df
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        type_filter: Optional[str] = None,
        exclude_ids: Optional[Sequence[Any]] = None,
    ) -> List[Tuple[float, dict]]:
        if not self.docs:
            return []
        q = _tokenize(query)
        exclude = set(exclude_ids or [])
        scores: List[Tuple[float, dict]] = []
        for i, doc in enumerate(self.docs):
            meta = self.meta[i]
            if exclude and meta.get("instance_id") in exclude:
                continue
            if type_filter:
                pt = normalize_problem_type(str(meta.get("problem_type", "")))
                tf = normalize_problem_type(type_filter)
                if pt != tf and not str(meta.get("problem_type", "")).startswith(type_filter):
                    continue
            dl = len(doc) or 1
            tf = Counter(doc)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                num = tf[term] * (self.k1 + 1)
                den = tf[term] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * num / den
            if s > 0:
                scores.append((s, meta))
        scores.sort(key=lambda x: -x[0])
        return scores[:top_k]


def _pick_column(columns: Sequence[str], *candidates: str) -> str:
    """Pick a real column name by exact then substring match (case-insensitive)."""
    cols = [c for c in columns if c is not None]
    if not cols:
        return "value"
    lower = {str(c).lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in cols:
        cl = str(c).lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c
    # Prefer a named id-like first column over empty / Unnamed
    for c in cols:
        if str(c).strip() and not str(c).startswith("Unnamed"):
            return c
    return cols[0]


def _path_role_hint(path: str) -> str:
    p = path.lower().replace("\\", "/")
    name = Path(p).name
    if "product" in p or "product" in name:
        return "products"
    if "capacit" in p or "capacit" in name:
        return "capacity"
    if "demand" in name or "customer" in name:
        return "demand"
    if "fixed" in name or "warehouse" in name:
        return "fixed"
    if "supply" in name:
        return "supply"
    if "transport" in name or "shipping" in name or name.startswith("cost"):
        return "cost"
    return ""


def _classify_flp_file(file_entry: dict) -> str:
    """Best-effort role for uncapacitated / fixed-charge location CSV layouts."""
    path = str(file_entry.get("path", "")).lower()
    name = Path(path).name.lower()
    cols = [str(c) for c in file_entry.get("columns", [])]
    cl = [c.lower() for c in cols]
    cl_set = set(cl)

    if "demand" in name or "demand_requirement" in name:
        return "demand"
    if "demand" in cl_set and any(k in cl_set for k in ("customer", "destination", "customer id")):
        return "demand"
    if any(k in cl_set for k in ("fixed_cost", "fixed_costs", "fixedcost", "fixed opening cost")):
        if "demand" not in cl_set and "plant" not in cl_set:
            return "fixed"
    if "plant" in cl_set and "fixed_cost" in cl_set:
        return "facility_transport"
    if "warehouse" in name or "facility_cost" in name or "service_center" in name:
        return "fixed"
    if "transport" in name or "shipping" in name:
        return "cost"
    if name == "cost.csv" and "fixed_cost" in cl_set:
        return "facility_transport"
    if name == "cost.csv" or (len(cols) >= 3 and cols[0].lower() in ("warehouse id", "origin")):
        return "cost"
    if "customer" in cl_set and len(cols) > 3 and "demand" not in cl_set:
        return "cost"
    return ""


def build_heuristic_plan(schema: dict, problem_type: str) -> dict:
    """Build a best-effort data_plan from schema columns (for dry-run / RAG examples)."""
    family = normalize_problem_type(problem_type)
    files = schema.get("files", [])
    if not files or files[0].get("error"):
        return example_data_plan(family)

    def cols(i: int) -> List[str]:
        return list(files[i].get("columns", [])) if i < len(files) else []

    def pick(i: int, *candidates: str) -> str:
        return _pick_column(cols(i), *candidates)

    if family == "TP" and len(files) >= 3:
        return {
            "problem_type": "TP",
            "tables": [
                {"file_index": 0, "role": "demand"},
                {"file_index": 1, "role": "supply"},
                {"file_index": 2, "role": "cost"},
            ],
            "bindings": {
                "demand_id": {"file_index": 0, "column": pick(0, "customer", "Customer", "store")},
                "demand": {"file_index": 0, "column": pick(0, "demand", "Demand", "Volume")},
                "supply_id": {"file_index": 1, "column": pick(1, "supplier", "source", "Unnamed: 0")},
                "supply": {"file_index": 1, "column": pick(1, "supply_capacity", "Supply", "Capacity", "supply")},
                "cost": {"file_index": 2, "column": pick(2, "C1", "Cost", "cost", "Transportation")},
            },
        }
    if family == "NRM":
        plan: dict[str, Any] = {
            "problem_type": "NRM",
            "tables": [{"file_index": 0, "role": "products"}],
            "bindings": {
                "obj_coeff": {"file_index": 0, "column": pick(0, "Revenue", "Profit", "Price")},
                "demand_ub": {"file_index": 0, "column": pick(0, "Demand", "demand")},
                "inventory_ub": {"file_index": 0, "column": pick(0, "Initial Inventory", "Inventory", "Stock")},
                "id_column": {"file_index": 0, "column": pick(0, "Product Name", "Product", "id_number")},
            },
        }
        c0 = cols(0)
        if any(str(c).lower() == "category" for c in c0):
            plan["row_filter"] = {
                "file_index": 0,
                "column": _pick_column(c0, "Category"),
                "op": "contains",
                "value": "Fashion",
            }
        return plan
    if family == "FLP":
        if not files or files[0].get("error"):
            return example_data_plan("FLP")

        role_to_idx: dict[str, int] = {}
        for i, f in enumerate(files):
            role = _classify_flp_file(f)
            if role and role not in role_to_idx:
                role_to_idx[role] = i

        if len(files) == 2:
            roles = [_classify_flp_file(f) for f in files]
            if "demand" in roles:
                dem_i = roles.index("demand")
                other_i = 1 - dem_i
            else:
                dem_i, other_i = 1, 0
            other_role = roles[other_i]

            if other_role == "facility_transport":
                fac_i = other_i
                plan: dict[str, Any] = {
                    "problem_type": "FLP",
                    "tables": [
                        {"file_index": fac_i, "role": "facility_transport"},
                        {"file_index": dem_i, "role": "demand"},
                    ],
                    "bindings": {
                        "facility_id": {
                            "file_index": fac_i,
                            "column": pick(fac_i, "plant", "Warehouse ID", "Facility", "warehouse"),
                        },
                        "fixed_cost": {
                            "file_index": fac_i,
                            "column": pick(fac_i, "fixed_cost", "fixed_costs", "Fixed_Cost", "FixedCost"),
                        },
                        "demand_id": {
                            "file_index": dem_i,
                            "column": pick(dem_i, "customer", "Customer ID", "Customer", "Destination"),
                        },
                        "demand": {"file_index": dem_i, "column": pick(dem_i, "demand", "Demand")},
                    },
                }
                cap_col = pick(fac_i, "capacity", "Capacity")
                if cap_col in cols(fac_i):
                    plan["bindings"]["capacity"] = {"file_index": fac_i, "column": cap_col}
                return plan

            fix_i = role_to_idx.get("fixed", other_i if other_role == "fixed" else 1)
            cost_i = role_to_idx.get("cost", other_i if other_role == "cost" else 0)
            return {
                "problem_type": "FLP",
                "tables": [
                    {"file_index": cost_i, "role": "cost"},
                    {"file_index": fix_i, "role": "fixed"},
                ],
                "bindings": {
                    "demand_id": {
                        "file_index": cost_i,
                        "column": pick(cost_i, "Customer", "customer", "Destination", "Origin"),
                    },
                    "facility_id": {
                        "file_index": fix_i,
                        "column": pick(fix_i, "Service Center", "Warehouse ID", "Facility", "warehouse"),
                    },
                    "fixed_cost": {
                        "file_index": fix_i,
                        "column": pick(
                            fix_i,
                            "Fixed Opening Cost",
                            "fixed_cost",
                            "Fixed_Cost",
                            "FixedCost",
                            "fixed_costs",
                        ),
                    },
                },
            }

        dem_i = role_to_idx.get("demand", 0)
        fix_i = role_to_idx.get("fixed", 1 if len(files) > 1 else 0)
        cost_i = role_to_idx.get("cost", 2 if len(files) > 2 else fix_i)
        if cost_i == fix_i and len(files) >= 3:
            for i in range(len(files)):
                if i not in (dem_i, fix_i):
                    cost_i = i
                    break

        return {
            "problem_type": "FLP",
            "tables": [
                {"file_index": dem_i, "role": "demand"},
                {"file_index": fix_i, "role": "fixed"},
                {"file_index": cost_i, "role": "cost"},
            ],
            "bindings": {
                "demand_id": {
                    "file_index": dem_i,
                    "column": pick(dem_i, "customer", "Customer ID", "Customer", "Destination", "store"),
                },
                "demand": {"file_index": dem_i, "column": pick(dem_i, "demand", "Demand")},
                "facility_id": {
                    "file_index": fix_i,
                    "column": pick(
                        fix_i,
                        "supplier",
                        "facility",
                        "warehouse",
                        "Warehouse ID",
                        "Facility",
                        "Service Center",
                        "Unnamed: 0",
                    ),
                },
                "fixed_cost": {
                    "file_index": fix_i,
                    "column": pick(fix_i, "fixed_costs", "fixed_cost", "Fixed_Cost", "FixedCost", "cost"),
                },
            },
        }
    if family == "RA" and len(files) >= 2:
        # Dataset_address order varies (often capacity.csv before products.csv).
        prod_idx, cap_idx = 0, 1
        for i, f in enumerate(files):
            hint = _path_role_hint(str(f.get("path", "")))
            fcols = {str(c).lower() for c in f.get("columns", [])}
            if hint == "products" or ({"value", "weight", "profit"} & fcols):
                prod_idx = i
            if hint == "capacity" or ({"capacity", "limit"} & fcols and "weight" not in fcols):
                cap_idx = i
        if prod_idx == cap_idx:
            prod_idx, cap_idx = 0, min(1, len(files) - 1)
        return {
            "problem_type": "RA",
            "tables": [
                {"file_index": cap_idx, "role": "capacity"},
                {"file_index": prod_idx, "role": "products"},
            ],
            "bindings": {
                "profit": {"file_index": prod_idx, "column": pick(prod_idx, "Value", "Profit", "Revenue")},
                "resource_use": {
                    "file_index": prod_idx,
                    "column": pick(prod_idx, "Weight", "Resource", "Usage"),
                },
                "resource_limit": {
                    "file_index": cap_idx,
                    "column": pick(cap_idx, "Capacity", "Limit"),
                },
            },
        }
    if family == "AP":
        c0 = cols(0)
        # Wide matrix if many numeric-looking task columns; else long agent/task/cost.
        wide = len(c0) >= 3 and not any(
            str(c).lower() in {"agent", "task", "manager", "project", "cost"} for c in c0[1:2]
        )
        if wide or any(str(c).upper().startswith("P") and str(c)[1:].isdigit() for c in c0[1:]):
            return {
                "problem_type": "AP",
                "tables": [{"file_index": 0, "role": "cost_matrix"}],
                "bindings": {
                    "cost_matrix": {"file_index": 0, "column": pick(0, "Manager", "Unnamed: 0", c0[0] if c0 else "id")},
                },
            }
        return {
            "problem_type": "AP",
            "tables": [{"file_index": 0, "role": "assignments"}],
            "bindings": {
                "agent": {"file_index": 0, "column": pick(0, "Manager", "agent", "Agent")},
                "task": {"file_index": 0, "column": pick(0, "Project", "task", "Task")},
                "cost": {"file_index": 0, "column": pick(0, "Cost", "cost")},
            },
        }
    # Mixture and the benchmark's "Others" subtypes have heterogeneous schemas;
    # never reuse the static few-shot bindings here because their column names are
    # only valid for the example dataset.
    if family == "Others":
        c0 = cols(0)
        bindings: dict[str, dict[str, Any]] = {
            "obj_coeff": {
                "file_index": 0,
                "column": pick(0, "value", "revenue", "profit", "requirement", "cost", "price", "selling"),
            },
            "id_column": {
                "file_index": 0,
                "column": pick(0, "item", "product", "time", "id", "name"),
            },
        }
        if any("capacity" in str(c).lower() for c in c0):
            bindings["capacity"] = {"file_index": 0, "column": pick(0, "capacity")}
        if any("weight" in str(c).lower() for c in c0):
            bindings["weight"] = {"file_index": 0, "column": pick(0, "weight")}
        elif any("labor" in str(c).lower() or "resource" in str(c).lower() for c in c0):
            bindings["resource_use"] = {
                "file_index": 0,
                "column": pick(0, "labor", "resource", "usage"),
            }
        if any("demand" in str(c).lower() for c in c0):
            bindings["demand_ub"] = {"file_index": 0, "column": pick(0, "demand")}
        if any("inventory" in str(c).lower() for c in c0):
            bindings["inventory_ub"] = {"file_index": 0, "column": pick(0, "inventory")}
        # Multi-table Others: bind extra numeric columns from file 1+
        for fi in range(1, len(schema.get("files") or [])):
            cf = cols(fi)
            if not cf:
                continue
            bindings.setdefault("resource_limit", {
                "file_index": fi,
                "column": pick(fi, "capacity", "limit", "budget"),
            })
            break
        return {
            "problem_type": "Others",
            "tables": [{"file_index": i, "role": "main" if i == 0 else f"aux_{i}"}
                       for i, _ in enumerate(schema.get("files") or []) if cols(i)],
            "bindings": bindings,
        }
    return example_data_plan(family)


def build_fallback_plan(schema: dict, problem_type: str) -> dict:
    """Build a schema-grounded plan that is safe to pass to code generation."""
    plan = build_heuristic_plan(schema, problem_type)
    ok, _ = verify_data_plan(schema, plan)
    if ok:
        return plan

    files = schema.get("files", [])
    usable = [(i, f) for i, f in enumerate(files) if not f.get("error") and f.get("columns")]
    if not usable:
        return {"problem_type": "Others", "tables": [], "bindings": {}}

    fi, file = usable[0]
    columns = list(file["columns"])
    lower = {str(c).lower(): c for c in columns}

    def pick(*candidates: str) -> str:
        return _pick_column(columns, *candidates)

    bindings: dict[str, dict[str, Any]] = {
        "obj_coeff": {
            "file_index": fi,
            "column": pick("value", "revenue", "profit", "requirement", "cost", "price"),
        },
        "id_column": {
            "file_index": fi,
            "column": pick("item", "product", "time", "id", "name"),
        },
    }
    if any("weight" in name for name in lower):
        bindings["weight"] = {"file_index": fi, "column": pick("weight")}
    elif any("labor" in name or "resource" in name for name in lower):
        bindings["resource_use"] = {
            "file_index": fi,
            "column": pick("labor", "resource", "usage"),
        }
    return {
        "problem_type": "Others",
        "tables": [{"file_index": fi, "role": "main"}],
        "bindings": bindings,
    }


def parse_label_model(raw: str) -> dict | None:
    """Parse Label-model cell; supports {data_plan, model_spec} or legacy data_plan-only."""
    text = (raw or "").strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if "data_plan" in obj:
        return obj
    if "bindings" in obj and "problem_type" in obj:
        return {"data_plan": obj}
    return None


def label_model_data_plan(raw: str) -> dict | None:
    parsed = parse_label_model(raw)
    if parsed and "data_plan" in parsed:
        return parsed["data_plan"]
    return None


def strip_problem_type(plan: dict) -> dict:
    """Return data_plan copy without deprecated problem_type field."""
    out = json.loads(json.dumps(plan or {}))
    out.pop("problem_type", None)
    return out


def _coerce_binding_ref(ref: Any, bindings: dict) -> Optional[str]:
    """Map LLM binding ref (name or {file_index,column}) → bindings key."""
    if isinstance(ref, str):
        return ref
    if not isinstance(ref, dict):
        return None
    col = ref.get("column")
    fi = ref.get("file_index", 0)
    if col is None:
        return None
    for name, b in bindings.items():
        if not isinstance(b, dict):
            continue
        if b.get("column") == col and b.get("file_index", 0) == fi:
            return str(name)
    for name, b in bindings.items():
        if isinstance(b, dict) and b.get("column") == col:
            return str(name)
    return None


def _normalize_ingest_sense(sense: Any) -> str:
    s = str(sense or "").strip().lower()
    if s in ("minimize", "min", "minimum"):
        return "minimize"
    if s in ("maximize", "max", "maximum"):
        return "maximize"
    return s


def _infer_weight_binding(bindings: dict) -> Optional[str]:
    for key in ("resource_use", "weight", "weights", "usage", "consumption"):
        if key in bindings:
            return key
    for key in bindings:
        if "weight" in key or "resource_use" in key or key.endswith("_use"):
            return key
    return None


def normalize_ingest_output(blob: dict) -> dict:
    """Repair common LLM ingest mistakes before schema/IR verification."""
    out = json.loads(json.dumps(blob or {}))
    plan = strip_problem_type(out.get("data_plan") or {})
    ir = out.get("model_ir") or {}

    rf = plan.get("row_filter")
    if isinstance(rf, str):
        plan["row_filter"] = None

    binds = plan.get("bindings")
    if isinstance(binds, list):
        fixed: dict[str, dict] = {}
        for item in binds:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("binding")
            if not name:
                continue
            fixed[str(name)] = {
                k: v for k, v in item.items() if k not in ("name", "binding")
            }
        plan["bindings"] = fixed

    bindings = plan.get("bindings") or {}
    ir["sense"] = _normalize_ingest_sense(ir.get("sense"))

    obj = ir.setdefault("objective", {})
    coeff_ref = _coerce_binding_ref(obj.get("coeff_binding"), bindings)
    if coeff_ref:
        obj["coeff_binding"] = coeff_ref

    binding_keys = (
        "ub_binding",
        "weight_binding",
        "limit_binding",
        "demand_binding",
        "cover_binding",
    )
    for c in ir.get("constraints") or []:
        if not isinstance(c, dict):
            continue
        for key in binding_keys:
            if key not in c:
                continue
            ref = _coerce_binding_ref(c[key], bindings)
            if ref:
                c[key] = ref
        recipe = c.get("recipe")
        if recipe in ("weighted_sum_le", "weighted_sum_ge") and not c.get("weight_binding"):
            inferred = _infer_weight_binding(bindings)
            if inferred:
                c["weight_binding"] = inferred
        if recipe in ("sum_eq", "cardinality_eq") and c.get("limit_value") is None and not c.get(
            "limit_binding"
        ):
            if "resource_limit" in bindings:
                c["limit_binding"] = "resource_limit"
            elif isinstance(bindings.get("limit"), dict) and bindings["limit"].get("value") is not None:
                c["limit_value"] = float(bindings["limit"]["value"])
        if recipe == "shift_cover_ge":
            if not c.get("demand_binding"):
                for cand in ("demand", "required", "need", "workers_needed"):
                    if cand in bindings:
                        c["demand_binding"] = cand
                        break
            if not c.get("cover_binding"):
                for cand in ("cover", "coverage", "shift_cover", "availability"):
                    if cand in bindings:
                        c["cover_binding"] = cand
                        break

    out["data_plan"] = plan
    out["model_ir"] = ir
    return out


def label_model_ir(raw: str) -> dict | None:
    parsed = parse_label_model(raw)
    if not parsed:
        return None
    ir = parsed.get("model_ir")
    if ir:
        return ir
    spec = parsed.get("model_spec")
    if spec:
        from .ir_codegen import normalize_model_ir  # noqa: WPS433

        ptype = str((parsed.get("data_plan") or {}).get("problem_type") or "Others")
        return normalize_model_ir(spec, ptype)
    return None


def plan_example_from_row(row: dict) -> dict:
    """Derive a structure few-shot plan from a Train row (prefer gold Label-model)."""
    gold_plan = label_model_data_plan(str(row.get("Label-model", "")))
    if gold_plan:
        return strip_problem_type(gold_plan)
    try:
        schema = extract_schema(str(row.get("Dataset_address", "")))
        ptype = str(row.get("Problem Type") or "Others")
        if schema.get("files") and not schema["files"][0].get("error"):
            return strip_problem_type(build_heuristic_plan(schema, ptype))
    except Exception:  # noqa: BLE001
        pass
    return strip_problem_type(example_data_plan(str(row.get("Problem Type") or "Others")))


def build_corpus_from_rows(
    rows: List[dict],
    *,
    k1: float = 1.2,
    b: float = 0.75,
    query_char_limit: int = 300,
) -> BM25Index:
    """Build a BM25 corpus over isomorphic structure fields."""
    from .structure_fields import join_structure_fields, structure_doc_from_row  # noqa: WPS433

    idx = BM25Index(k1=k1, b=b)
    for row in rows:
        sdoc = structure_doc_from_row(row, query_char_limit=query_char_limit)
        text = join_structure_fields(sdoc)
        idx.add(text, {
            "instance_id": row.get("instance_id"),
            "source": row.get("source"),
            "query": row.get("Query"),
            "structure_doc": sdoc,
            "data_plan_example": plan_example_from_row(row),
        })
    idx.build()
    return idx


# Verifier


def apply_row_filter(df: pd.DataFrame, rf: dict) -> pd.DataFrame:
    col = rf["column"]
    op = rf.get("op", "contains")
    val = rf.get("value")
    if op == "contains":
        return df[df[col].astype(str).str.contains(str(val), na=False)]
    if op == "eq":
        return df[df[col] == val]
    if op == "ne":
        return df[df[col] != val]
    if op == "in":
        return df[df[col].isin(val if isinstance(val, list) else [val])]
    raise ValueError(f"unknown row_filter op: {op}")


def verify_data_plan(schema: dict, plan: dict) -> Tuple[bool, List[str]]:
    errors = validate_json_schema(plan, DATA_PLAN_SCHEMA)
    if errors:
        return False, errors

    files = schema.get("files", [])

    for name, bind in plan.get("bindings", {}).items():
        fi = bind.get("file_index", 0)
        col = bind.get("column")
        if fi >= len(files):
            errors.append(f"binding {name}: file_index {fi} out of range")
            continue
        f = files[fi]
        if f.get("error"):
            errors.append(f"binding {name}: file {fi} unreadable: {f['error']}")
            continue
        if col not in f.get("columns", []):
            errors.append(f"binding {name}: column '{col}' not in {f.get('columns')}")

    rf = plan.get("row_filter")
    if rf:
        fi = rf.get("file_index", 0)
        if fi < len(files) and not files[fi].get("error"):
            path = resolve_repo_path(files[fi]["path"])
            try:
                df = pd.read_csv(path, encoding="utf-8", low_memory=False)
                sub = apply_row_filter(df, rf)
                if len(sub) == 0:
                    errors.append("row_filter yields empty dataframe")
            except Exception as e:  # noqa: BLE001
                errors.append(f"row_filter apply failed: {e}")

    return len(errors) == 0, errors


# LLM helpers


def extract_json_block(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"(\{.*\})", text, re.S)
    if m:
        return json.loads(m.group(1))
    raise ValueError("no JSON object found in LLM output")


def extract_python_block(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    if "import gurobipy" in text or "gp.Model" in text:
        return text
    raise ValueError("no python code block found")


@dataclass
class CallRecord:
    stage: str
    role: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Optional[float] = None
    cost_status: str = "unknown"
    prompt_version: str = "v0"
    error: Optional[str] = None


@dataclass
class InstanceResult:
    instance_id: int
    query: str
    gold_type: str
    predicted_type: Optional[str] = None
    data_plan: Optional[dict] = None
    model_spec: Optional[dict] = None
    verifier_ok: bool = False
    verifier_errors: List[str] = field(default_factory=list)
    code: str = ""
    status: str = "pending"
    plan_invalid: bool = False
    ir_valid: bool = False
    ir_errors: List[str] = field(default_factory=list)
    calls: List[CallRecord] = field(default_factory=list)
    stages: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


class LLMRunner:
    """Thin wrapper around leanopt_exp or dry-run."""

    def __init__(
        self,
        cfg: Any = None,
        dry_run: bool = False,
        pricing: Optional[dict] = None,
        prompts: Optional[dict] = None,
    ):
        self.cfg = cfg
        self.dry_run = dry_run
        self.pricing = pricing or {}
        self.prompts = prompts or {}
        self._llms: dict[str, Any] = {}
        self._llm_lock = threading.Lock()

    def _get_llm(self, role: str):
        with self._llm_lock:
            if role in self._llms:
                return self._llms[role]
            if self.dry_run or self.cfg is None:
                return None
            sys.path.insert(0, str(REPO_ROOT / "vendor"))
            import leanopt_exp as lx  # noqa: WPS433

            self._llms[role] = lx.build_llm(self.cfg, role)
            return self._llms[role]

    def invoke(self, role: str, system: str, user: str, stage: str = "") -> Tuple[str, CallRecord]:
        t0 = time.perf_counter()
        rec = CallRecord(stage=stage or role, role=role, latency_s=0.0, prompt_version="v0")
        if self.dry_run or self._get_llm(role) is None:
            rec.latency_s = round(time.perf_counter() - t0, 3)
            rec.cost_status = "dry_run"
            return self._mock_response(role, user), rec
        llm = self._get_llm(role)
        from langchain_core.messages import HumanMessage, SystemMessage  # noqa: WPS433

        try:
            sys.path.insert(0, str(REPO_ROOT))
            import leanopt_exp as lx  # noqa: WPS433

            with lx.stage(stage or role):
                resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
            text = resp.content if hasattr(resp, "content") else str(resp)
        except Exception as e:  # noqa: BLE001
            rec.error = str(e)
            rec.latency_s = round(time.perf_counter() - t0, 3)
            raise
        rec.latency_s = round(time.perf_counter() - t0, 3)
        self._fill_usage(rec)
        return text, rec

    def _fill_usage(self, rec: CallRecord) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        try:
            import leanopt_exp as lx  # noqa: WPS433

            inst = lx._CURRENT_RECORD.get()  # noqa: SLF001
            if inst and inst.calls:
                last = inst.calls[-1]
                rec.prompt_tokens = int(last.get("prompt_tokens") or 0)
                rec.completion_tokens = int(last.get("completion_tokens") or 0)
                rec.total_tokens = int(last.get("total_tokens") or 0)
                rec.cost_usd = last.get("cost_usd")
                rec.cost_status = "estimated" if rec.cost_usd is None else "ok"
        except Exception:  # noqa: BLE001
            rec.cost_status = "missing_usage"

        inp = self.pricing.get("input_per_1m")
        out = self.pricing.get("output_per_1m")
        if rec.cost_usd is None and inp and out:
            rec.cost_usd = (
                rec.prompt_tokens * float(inp) + rec.completion_tokens * float(out)
            ) / 1_000_000
            rec.cost_status = "estimated"
        elif rec.cost_usd is None:
            rec.cost_status = "missing_price"

    def _mock_response(self, role: str, user: str) -> str:
        if role == "classifier":
            for t in ("TP", "NRM", "RA", "AP", "FLP"):
                if f"Problem type: {t}" in user or t.lower() in user.lower()[:200]:
                    pass
            if "transportation" in user.lower() or "TP_testing" in user:
                return "TP"
            if "Revenue" in user or "NRM" in user:
                return "NRM"
            if "Problem type:" in user:
                line = [ln for ln in user.splitlines() if "Problem type:" in ln]
                if line:
                    return line[0].split(":", 1)[1].strip()
            return "Others"
        if role == "data_planner":
            pt = "NRM"
            for t in ("TP", "NRM", "RA", "AP", "FLP", "Others"):
                if f"Problem type: {t}" in user:
                    pt = t
                    break
            # parse schema block for heuristic plan
            schema_files = []
            if "Schema:" in user:
                try:
                    addr_start = user.find("File 0:")
                    if addr_start >= 0:
                        schema_part = user[addr_start:]
                        paths = re.findall(r"File \d+: (.+)", schema_part)
                        cols_matches = re.findall(r"columns: (\[.*?\])", schema_part)
                        for i, p in enumerate(paths):
                            entry = {"path": p.strip(), "columns": [], "error": None}
                            if i < len(cols_matches):
                                entry["columns"] = json.loads(cols_matches[i].replace("'", '"'))
                            schema_files.append(entry)
                except Exception:  # noqa: BLE001
                    pass
            schema = {"files": schema_files} if schema_files else {"files": []}
            if schema_files:
                plan = build_heuristic_plan(schema, pt)
            else:
                plan = example_data_plan(pt)
                plan.pop("row_filter", None)
            if "model_ir" in user.lower() or "Return one JSON object" in user:
                ir, _ = _fallback_ir_for_plan(plan, pt)
                return json.dumps({"data_plan": plan, "model_ir": ir}, indent=2)
            return json.dumps(plan, indent=2)
        if role == "modeler":
            pt = "NRM"
            for t in ("TP", "NRM", "RA", "AP", "FLP", "Others"):
                if f"Problem type: {t}" in user or f'"problem_type": "{t}"' in user:
                    pt = t
                    break
            return json.dumps(default_model_spec(pt), indent=2)
        if role == "bare":
            return "```python\nimport gurobipy as gp\nprint('Optimal objective: 0.0')\n```"
        if role == "rag_judge":
            return json.dumps({
                "type_match": 4,
                "binding_overlap": 3,
                "constraint_role_match": 3,
                "would_help_plan": True,
                "rationale": "dry-run mock",
            })
        return "{}"


# Pipeline stages


def classify_instance(
    query: str,
    runner: LLMRunner,
    rag_index: Optional[BM25Index] = None,
    rag_k: int = 2,
    exclude_id: Any = None,
    prompt: str = "",
    schema: Optional[dict] = None,
) -> Tuple[str, List[CallRecord], dict]:
    """Schema-aware BM25 + LLM classification."""
    rag_meta = {"hits": [], "recall_at_k": None}
    ctx = ""
    if rag_index:
        hits = rag_index.search(query, top_k=rag_k, exclude_ids=[exclude_id])
        rag_meta["hits"] = [{"score": s, **m} for s, m in hits]
        if hits:
            ctx = "\n".join(
                f"- type={m.get('problem_type')} query={str(m.get('query',''))[:120]}"
                for _, m in hits
            )
    schema_block = schema_to_prompt(schema) if schema else "(none)"
    user = (
        f"Query:\n{query}\n\n"
        f"CSV Schema:\n{schema_block}\n\n"
        f"Retrieved examples:\n{ctx or '(none)'}"
    )
    text, rec = runner.invoke(
        "classifier",
        prompt or runner.prompts.get("classifier", ""),
        user,
        "classification",
    )
    pred = text.strip().splitlines()[0].strip()
    return pred, [rec], rag_meta


def plan_data(
    query: str,
    schema: dict,
    problem_type: str,
    runner: LLMRunner,
    rag_index: Optional[BM25Index] = None,
    rag_k: int = 2,
    exclude_id: Any = None,
    max_retries: int = 2,
    prompt: str = "",
) -> Tuple[Optional[dict], List[CallRecord], List[str]]:
    """Legacy single-shot planner (Query → BM25 examples → plan)."""
    calls: List[CallRecord] = []
    feedback: List[str] = []
    plan = None
    sys_prompt = prompt or runner.prompts.get("data_planner", "")
    examples = ""
    if rag_index:
        hits = rag_index.search(
            query, top_k=rag_k, type_filter=problem_type, exclude_ids=[exclude_id]
        )
        if hits:
            examples = json.dumps([m.get("data_plan_example") for _, m in hits], indent=2)

    for attempt in range(max_retries + 1):
        user = (
            f"Problem type: {problem_type}\nQuery:\n{query}\n\n"
            f"Schema:\n{schema_to_prompt(schema)}\n\n"
            f"Structure examples:\n{examples or json.dumps(example_data_plan(problem_type), indent=2)}\n"
        )
        if feedback:
            user += f"\nPrevious errors (fix these):\n" + "\n".join(feedback)
        text, rec = runner.invoke("data_planner", sys_prompt, user, "data_planner")
        calls.append(rec)
        try:
            plan = extract_json_block(text)
            plan["problem_type"] = normalize_problem_type(problem_type)
            ok, errs = verify_data_plan(schema, plan)
            if ok:
                return plan, calls, []
            feedback = errs
        except Exception as e:  # noqa: BLE001
            feedback = [str(e)]
    if runner.dry_run:
        plan = build_heuristic_plan(schema, problem_type)
        ok, errs = verify_data_plan(schema, plan)
        if ok:
            return plan, calls, []
        return plan, calls, errs or feedback
    return plan, calls, feedback


def build_retrieval_fields(
    draft: Optional[dict],
    query: str,
    *,
    query_char_limit: int = 300,
) -> dict:
    """Build isomorphic retrieval fields from draft plan (no CSV values)."""
    from .structure_fields import build_retrieval_fields as _build  # noqa: WPS433

    return _build(draft, query, query_char_limit=query_char_limit)


def build_retrieval_query(
    query: str,
    draft: Optional[dict],
    *,
    query_char_limit: int = 300,
) -> str:
    """Legacy string query — joined structure fields for logging."""
    from .structure_fields import join_structure_fields  # noqa: WPS433

    return join_structure_fields(
        build_retrieval_fields(draft, query, query_char_limit=query_char_limit)
    )


def plan_draft(
    query: str,
    schema: dict,
    runner: LLMRunner,
    prompt: str = "",
    *,
    max_retries: int = 1,
    problem_type: str = "",
) -> Tuple[dict, List[CallRecord], bool, List[str]]:
    """Coarse modeling without retrieval examples (Agentic draft step)."""
    calls: List[CallRecord] = []
    sys_prompt = (
        prompt
        or runner.prompts.get("data_planner_draft")
        or runner.prompts.get("data_planner", "")
    )
    feedback: List[str] = []
    draft: Optional[dict] = None
    errors: List[str] = []
    for attempt in range(max(0, int(max_retries)) + 1):
        user = (
            f"Query:\n{query}\n\n"
            f"Schema:\n{schema_to_prompt(schema)}\n\n"
            "Produce a DRAFT data_plan JSON for retrieval.\n"
            "You MUST include model_sketch: {sense, variables, constraints_brief}.\n"
            "Do NOT include problem_type."
        )
        if feedback:
            user += "\nPrevious errors (fix these):\n" + "\n".join(feedback)
        text, rec = runner.invoke("data_planner", sys_prompt, user, "data_planner_draft")
        calls.append(rec)
        try:
            draft = extract_json_block(text)
            draft.pop("problem_type", None)
            ok, errors = verify_data_plan(schema, draft)
            sketch = draft.get("model_sketch") if isinstance(draft, dict) else None
            if not isinstance(sketch, dict) or not sketch:
                errors = list(errors or []) + [
                    "model_sketch is required: {sense, variables, constraints_brief}"
                ]
                ok = False
            if ok:
                return draft, calls, True, []
            feedback = errors
        except Exception as e:  # noqa: BLE001
            errors = [str(e)]
            feedback = errors
    fallback = strip_problem_type(build_fallback_plan(schema, problem_type or "Others"))
    if draft and isinstance(draft.get("model_sketch"), dict):
        fallback["model_sketch"] = draft["model_sketch"]
    return fallback, calls, False, errors

def plan_refine(
    query: str,
    schema: dict,
    runner: LLMRunner,
    *,
    draft: Optional[dict] = None,
    examples: Optional[List[dict]] = None,
    max_retries: int = 2,
    prompt: str = "",
    problem_type: str = "",
) -> Tuple[Optional[dict], List[CallRecord], List[str]]:
    """Refine planner with draft + retrieved structure examples."""
    calls: List[CallRecord] = []
    feedback: List[str] = []
    plan = None
    sys_prompt = (
        prompt
        or runner.prompts.get("data_planner_refine")
        or runner.prompts.get("data_planner", "")
    )
    ex_list = [strip_problem_type(e) for e in (examples or []) if isinstance(e, dict)]
    if not ex_list:
        ex_list = [strip_problem_type(example_data_plan(problem_type or "Others"))]
    examples_json = json.dumps(ex_list, indent=2, ensure_ascii=False)
    draft_json = json.dumps(strip_problem_type(draft or {}), indent=2, ensure_ascii=False)

    for _attempt in range(max_retries + 1):
        user = (
            f"Query:\n{query}\n\n"
            f"Schema:\n{schema_to_prompt(schema)}\n\n"
            f"Draft plan (auxiliary; Query+Schema take priority):\n{draft_json}\n\n"
            f"Retrieved structure examples:\n{examples_json}\n"
        )
        if feedback:
            user += "\nPrevious errors (fix these):\n" + "\n".join(feedback)
        text, rec = runner.invoke("data_planner", sys_prompt, user, "data_planner_refine")
        calls.append(rec)
        try:
            plan = extract_json_block(text)
            plan.pop("problem_type", None)
            ok, errs = verify_data_plan(schema, plan)
            if ok:
                return plan, calls, []
            feedback = errs
        except Exception as e:  # noqa: BLE001
            feedback = [str(e)]
    if runner.dry_run:
        plan = strip_problem_type(build_heuristic_plan(schema, problem_type or "Others"))
        ok, errs = verify_data_plan(schema, plan)
        if ok:
            return plan, calls, []
        return plan, calls, errs or feedback
    return plan, calls, feedback


def _others_ir_from_plan(data_plan: dict) -> Tuple[dict, bool]:
    """Build Others IR from bindings. Returns (ir, constructable)."""
    ir = default_model_ir("Others")
    bindings = (data_plan or {}).get("bindings") or {}
    constraints: List[dict] = []
    if "capacity" in bindings:
        constraints.append({"recipe": "per_index_ub", "ub_binding": "capacity"})
    if "inventory_ub" in bindings:
        constraints.append({"recipe": "per_index_ub", "ub_binding": "inventory_ub"})
    if "demand_ub" in bindings:
        constraints.append({"recipe": "per_index_ub", "ub_binding": "demand_ub"})
    if "weight" in bindings:
        lim = bindings.get("limit", {})
        c: dict[str, Any] = {"recipe": "weighted_sum_le", "weight_binding": "weight"}
        if isinstance(lim, dict) and lim.get("value") is not None:
            c["limit_value"] = float(lim["value"])
        elif "resource_limit" in bindings:
            c["limit_binding"] = "resource_limit"
        else:
            c["limit_value"] = 15.0
        constraints.append(c)
    if "resource_use" in bindings:
        c = {"recipe": "weighted_sum_le", "weight_binding": "resource_use"}
        if "resource_limit" in bindings:
            c["limit_binding"] = "resource_limit"
        else:
            c["limit_value"] = float((bindings.get("limit") or {}).get("value", 0) or 0)
        constraints.append(c)
    # Multiple resource columns: resource_use_*, weight_* → repeated weighted_sum_le
    for key, b in bindings.items():
        if not isinstance(b, dict):
            continue
        if key.startswith("resource_use_") or key.startswith("weight_"):
            c = {"recipe": "weighted_sum_le", "weight_binding": key}
            lim_key = key.replace("resource_use_", "resource_limit_").replace("weight_", "limit_")
            if lim_key in bindings:
                c["limit_binding"] = lim_key
            elif "resource_limit" in bindings:
                c["limit_binding"] = "resource_limit"
            elif isinstance(bindings.get("limit"), dict) and bindings["limit"].get("value") is not None:
                c["limit_value"] = float(bindings["limit"]["value"])
            constraints.append(c)
    coeff = None
    for key in ("obj_coeff", "profit", "value", "revenue", "cost"):
        if key in bindings:
            coeff = key
            break
    constructable = bool(coeff) or bool(constraints)
    if coeff:
        ir["objective"]["coeff_binding"] = coeff
    elif not bindings:
        constructable = False
    else:
        # Prefer any numeric-looking binding as weak objective rather than blind obj_coeff
        for key in bindings:
            if key in ("id_column", "agent", "task", "limit", "cost_matrix"):
                continue
            ir["objective"]["coeff_binding"] = key
            constructable = True
            break
        else:
            ir["objective"]["coeff_binding"] = "obj_coeff"
            constructable = False
    ir["constraints"] = constraints
    return ir, constructable


def _fallback_ir_for_plan(data_plan: dict, problem_type: str = "") -> Tuple[dict, bool]:
    """Binding-driven IR; typed defaults only when bindings are empty."""
    ir, ok = _others_ir_from_plan(data_plan)
    if ok:
        return ir, True
    if problem_type:
        return default_model_spec(problem_type), True
    return default_model_spec("Others"), False


_RECIPE_HINT = (
    "\nAllowed constraint recipes ONLY: "
    "per_index_ub, weighted_sum_le, weighted_sum_ge, sum_le, sum_eq, cardinality_eq, "
    "shift_cover_ge, transport_demand_ge, transport_supply_le, assign_row_le, "
    "assign_col_eq, facility_demand_ge, facility_link.\n"
    "variables[].vtype must be one of CONTINUOUS, INTEGER, BINARY (uppercase).\n"
    "Output model_ir JSON with sense, variables, objective.coeff_binding, "
    "constraints[].recipe — never free-form expr strings for production constraints."
)


def build_model_spec(
    query: str,
    data_plan: dict,
    runner: LLMRunner,
    prompt: str = "",
    *,
    max_retries: int = 2,
) -> Tuple[dict, List[CallRecord], List[str], Dict[str, Any]]:
    """Modeler with schema/IR reflexion. Meta flags: modeler_retry_ok, modeler_fallback, ir_unconstructable."""
    calls: List[CallRecord] = []
    meta: Dict[str, Any] = {
        "modeler_retry_ok": False,
        "modeler_fallback": False,
        "ir_unconstructable": False,
        "modeler_attempts": 0,
    }
    sys_prompt = prompt or runner.prompts.get("modeler", "")
    ptype = data_plan.get("problem_type", "Others")
    feedback: List[str] = []
    last_errs: List[str] = []

    for attempt in range(max(0, int(max_retries)) + 1):
        meta["modeler_attempts"] = attempt + 1
        user = (
            f"Query:\n{query}\n\nValidated data_plan:\n{json.dumps(data_plan, indent=2)}"
            f"{_RECIPE_HINT}"
        )
        if feedback:
            user += "\nPrevious errors (fix these):\n" + "\n".join(feedback)
        text, rec = runner.invoke("modeler", sys_prompt, user, "modeler")
        calls.append(rec)
        try:
            spec = extract_json_block(text)
            if "model_ir" in spec and isinstance(spec["model_ir"], dict):
                spec = spec["model_ir"]
            if "model_spec" in spec and isinstance(spec["model_spec"], dict) and "sense" not in spec:
                spec = spec["model_spec"]
            errs = validate_json_schema(spec, MODEL_SPEC_SCHEMA)
            ir = normalize_model_ir(spec, ptype)
            if normalize_problem_type(ptype) == "Others" and not ir.get("constraints"):
                enriched, _ok = _others_ir_from_plan(data_plan)
                if enriched.get("constraints"):
                    ir = enriched
            ok_ir, ir_errs = verify_model_ir(data_plan, ir)
            if not errs and ok_ir:
                if attempt > 0:
                    meta["modeler_retry_ok"] = True
                return ir, calls, [], meta
            last_errs = (errs or []) + (ir_errs or [])
            feedback = last_errs
        except Exception as e:  # noqa: BLE001
            last_errs = [str(e)]
            feedback = last_errs

    fallback, constructable = _fallback_ir_for_plan(data_plan, ptype)
    meta["modeler_fallback"] = True
    meta["ir_unconstructable"] = not constructable
    return fallback, calls, last_errs or ["modeler failed after retries"], meta


def plan_and_model_joint(
    query: str,
    schema: dict,
    runner: LLMRunner,
    *,
    examples: Optional[List[dict]] = None,
    max_retries: int = 2,
    prompt: str = "",
    problem_type: str = "",
) -> Tuple[Optional[dict], Optional[dict], List[CallRecord], List[str], List[str]]:
    """Single LLM call producing {data_plan, model_ir} with validation feedback retries."""
    calls: List[CallRecord] = []
    feedback: List[str] = []
    sys_prompt = (
        prompt
        or runner.prompts.get("planner_modeler_joint")
        or (
            "Output STRICT JSON with keys data_plan and model_ir. "
            "data_plan: tables, bindings, optional row_filter (no problem_type). "
            "model_ir: sense, variables, objective.coeff_binding, constraints with recipe only."
        )
    )
    ex_list = [strip_problem_type(e) for e in (examples or []) if isinstance(e, dict)]
    if not ex_list:
        ex_list = [strip_problem_type(example_data_plan(problem_type or "Others"))]
    examples_json = json.dumps(ex_list, indent=2, ensure_ascii=False)
    plan = None
    ir = None
    plan_errs: List[str] = []
    ir_errs: List[str] = []
    for _attempt in range(max_retries + 1):
        user = (
            f"Query:\n{query}\n\n"
            f"Schema:\n{schema_to_prompt(schema)}\n\n"
            f"Structure examples:\n{examples_json}\n"
            f"{_RECIPE_HINT}\n"
            "Return one JSON object: {\"data_plan\": {...}, \"model_ir\": {...}}"
        )
        if feedback:
            user += "\nPrevious errors (fix these):\n" + "\n".join(feedback)
        try:
            text, rec = runner.invoke(
                "data_planner", sys_prompt, user, "planner_modeler_joint"
            )
        except Exception as e:  # noqa: BLE001
            feedback = [str(e)]
            continue
        calls.append(rec)
        try:
            blob = extract_json_block(text)
            plan = blob.get("data_plan") or blob
            ir = blob.get("model_ir") or blob.get("model_spec")
            if not isinstance(plan, dict):
                feedback = ["data_plan missing"]
                continue
            plan.pop("problem_type", None)
            ok_p, plan_errs = verify_data_plan(schema, plan)
            if ir is None:
                ir_errs = ["model_ir missing"]
                feedback = plan_errs + ir_errs
                continue
            ir = normalize_model_ir(ir, problem_type or "Others")
            if not ir.get("constraints"):
                enriched, _ok = _others_ir_from_plan(plan)
                if enriched.get("constraints"):
                    ir = enriched
            ok_i, ir_errs = verify_model_ir(plan, ir)
            if ok_p and ok_i:
                return plan, ir, calls, [], []
            feedback = (plan_errs or []) + (ir_errs or [])
        except Exception as e:  # noqa: BLE001
            feedback = [str(e)]
    if runner.dry_run:
        plan = strip_problem_type(build_heuristic_plan(schema, problem_type or "Others"))
        ir, _ = _fallback_ir_for_plan(plan, problem_type)
        return plan, ir, calls, [], []
    if plan is None:
        plan = strip_problem_type(build_fallback_plan(schema, problem_type or "Others"))
        plan_errs = plan_errs or feedback or ["joint plan failed"]
    if ir is None and plan is not None:
        ir, _ = _fallback_ir_for_plan(plan, problem_type)
        ir_errs = ir_errs or feedback or ["joint model_ir failed"]
    return plan, ir, calls, plan_errs or feedback, ir_errs or feedback


def run_bare(
    query: str,
    schema: dict,
    runner: LLMRunner,
    prompt: str = "",
    *,
    data_plan: Optional[dict] = None,
    model_sketch: Optional[dict] = None,
    structure_examples: Optional[List[dict]] = None,
) -> Tuple[str, List[CallRecord]]:
    """Direct Gurobi codegen. Optional plan/sketch/examples guide hard Others cases."""
    sys_prompt = prompt or runner.prompts.get("bare_codegen", "")
    parts = [
        f"Query:\n{query}",
        f"CSV Schema:\n{schema_to_prompt(schema)}",
    ]
    if data_plan:
        parts.append(
            "Structural data_plan hint (column bindings only; verify against schema):\n"
            + json.dumps(data_plan, ensure_ascii=False, indent=2)[:4000]
        )
    if model_sketch:
        parts.append(
            "Model sketch hint:\n"
            + json.dumps(model_sketch, ensure_ascii=False, indent=2)[:1500]
        )
    if structure_examples:
        parts.append(
            "Retrieved structure examples (hints only):\n"
            + json.dumps(structure_examples, ensure_ascii=False, indent=2)[:3000]
        )
    user = "\n\n".join(parts)
    text, rec = runner.invoke("bare", sys_prompt, user, "bare_codegen")
    try:
        code = extract_python_block(text)
    except ValueError:
        code = text
    return code, [rec]


def _should_bare_escape(
    *,
    hybrid_escape: bool,
    escape_on_unconstructable: bool,
    ir_unconstructable: bool,
    force: bool = False,
) -> bool:
    if force:
        return True
    if not hybrid_escape:
        return False
    if escape_on_unconstructable and ir_unconstructable:
        return True
    return False


def run_sdc_pipeline(
    row: dict,
    runner: LLMRunner,
    *,
    oracle_type: bool = False,
    use_classification: bool = False,
    use_rag: bool = True,
    rag_index: Optional[BM25Index] = None,
    retriever: Any = None,
    rag_k: int = 2,
    max_planner_retries: int = 2,
    prompts: Optional[dict[str, str]] = None,
    repo_root: Path | None = None,
    never_abort: bool = True,
    rag_mode: str = "legacy_bm25",
    query_char_limit: int = 300,
    no_type_routing: bool = False,
    joint_plan_model: bool = False,
    codegen_mode: str = "ir_recipes",
    filter_by_type: Optional[bool] = None,
    max_modeler_retries: int = 2,
    draft_retries: int = 1,
    hybrid_escape: bool = True,
    escape_on_unconstructable: bool = True,
    escape_on_codegen_fail: bool = True,
) -> InstanceResult:
    """Full SDC path for one benchmark row (no classification; multi-field RAG).

    rag_mode: agentic_multifield_rerank (default) — draft → 3-field retrieve → refine
    joint_plan_model: single LLM call for data_plan + model_ir (sdc_rag_joint)
    """
    prompts = prompts or runner.prompts
    root = repo_root or REPO_ROOT
    iid = row.get("instance_id", row.get("index", -1))
    query = str(row.get("Query", ""))
    gold = str(row.get("Problem Type") or row.get("source") or "")
    dataset = str(row.get("Dataset_address", ""))

    if retriever is not None:
        rag_mode = getattr(retriever, "mode", rag_mode) or rag_mode
        rag_k = int(getattr(retriever, "top_k", rag_k) or rag_k)
        bm25_for_cls = getattr(retriever, "bm25", None)
    else:
        bm25_for_cls = rag_index if use_rag else None

    agentic = rag_mode.startswith("agentic") and use_rag

    result = InstanceResult(instance_id=iid, query=query, gold_type=gold)
    result.extra["retrieval_mode"] = rag_mode if use_rag else "none"
    result.extra["codegen_mode"] = codegen_mode
    result.extra["rag_scope"] = "full_train"
    result.extra["routing_mode"] = "no_classify"
    result.predicted_type = None
    t0 = time.perf_counter()
    try:
        schema = extract_schema(dataset, root)
    except Exception as e:  # noqa: BLE001
        if not never_abort:
            raise
        schema = {"files": []}
        result.extra["schema_error"] = str(e)
        result.extra.setdefault("stage_fallbacks", []).append("schema_fallback")
    result.stages["schema"] = round(time.perf_counter() - t0, 3)

    ptype = ""

    draft: Optional[dict] = None
    retrieval_query = ""
    plan: Optional[dict] = None
    plan_calls: List[CallRecord] = []
    plan_errs: List[str] = []
    spec: Optional[dict] = None
    joint_done = False

    type_filter_arg = None

    if joint_plan_model:
        examples: List[dict] = []
        t_ret = time.perf_counter()
        try:
            if use_rag and retriever is not None:
                fields = build_retrieval_fields(None, query, query_char_limit=query_char_limit)
                if agentic:
                    draft, draft_calls, draft_ok, draft_errs = plan_draft(
                        query, schema, runner,
                        prompt=prompts.get("data_planner_draft", ""),
                        max_retries=draft_retries,
                    )
                    result.calls.extend(draft_calls)
                    result.extra["draft_plan"] = draft
                    result.extra["draft_ok"] = draft_ok
                    if draft_errs:
                        result.extra["draft_errors"] = draft_errs
                    fields = build_retrieval_fields(draft, query, query_char_limit=query_char_limit)
                result.extra["retrieval_fields"] = fields
                result.extra["retrieval_query"] = build_retrieval_query(
                    query, draft, query_char_limit=query_char_limit
                )[:500]
                ret = retriever.retrieve(fields, exclude_id=iid, top_k=rag_k)
                examples = ret.example_plans()
                result.extra.update(ret.to_log_dict(result.extra.get("retrieval_query", "")))
            result.stages["retrieve"] = round(time.perf_counter() - t_ret, 3)

            t_joint = time.perf_counter()
            plan, spec, plan_calls, plan_errs, ir_errs = plan_and_model_joint(
                query, schema, runner,
                examples=examples,
                max_retries=max_planner_retries,
                prompt=prompts.get("planner_modeler_joint", ""),
            )
            result.calls.extend(plan_calls)
            result.stages["planner_modeler_joint"] = round(time.perf_counter() - t_joint, 3)
            result.data_plan = plan
            result.model_spec = spec
            if plan_errs or plan is None:
                result.plan_invalid = True
                result.verifier_ok = False
                result.verifier_errors = plan_errs or ["joint plan failed"]
                if never_abort and plan is None:
                    plan = strip_problem_type(build_fallback_plan(schema, "Others"))
                    result.data_plan = plan
                    result.extra.setdefault("stage_fallbacks", []).append("plan_fallback")
            else:
                ok, verr = verify_data_plan(schema, plan)
                result.verifier_ok = ok
                result.verifier_errors = verr
                if not ok:
                    result.plan_invalid = True
                    if never_abort:
                        plan = strip_problem_type(build_fallback_plan(schema, "Others"))
                        result.data_plan = plan
                        result.extra.setdefault("stage_fallbacks", []).append("plan_fallback")
            if ir_errs or spec is None:
                result.ir_valid = False
                result.ir_errors = ir_errs or ["joint model_ir missing"]
                if never_abort:
                    spec, constructable = _fallback_ir_for_plan(plan or {}, ptype)
                    result.model_spec = spec
                    result.extra["modeler_fallback"] = True
                    result.extra.setdefault("stage_fallbacks", []).append("modeler_fallback")
                    if not constructable:
                        result.extra["ir_unconstructable"] = True
            elif plan is not None and spec is not None:
                ok_ir, ir_e = verify_model_ir(plan, spec)
                result.ir_valid = ok_ir
                result.ir_errors = ir_e
            joint_done = True
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            result.extra["joint_error"] = str(e)
            plan = strip_problem_type(build_fallback_plan(schema, "Others"))
            spec, constructable = _fallback_ir_for_plan(plan, ptype)
            result.data_plan = plan
            result.model_spec = spec
            result.plan_invalid = True
            result.ir_valid = False
            result.extra.setdefault("stage_fallbacks", []).append("plan_fallback")
            result.extra.setdefault("stage_fallbacks", []).append("modeler_fallback")
            if not constructable:
                result.extra["ir_unconstructable"] = True
            joint_done = True
    elif agentic:
        t_draft = time.perf_counter()
        try:
            draft, draft_calls, draft_ok, draft_errs = plan_draft(
                query,
                schema,
                runner,
                prompt=prompts.get("data_planner_draft", ""),
                max_retries=draft_retries,
            )
            result.calls.extend(draft_calls)
            result.extra["draft_plan"] = draft
            result.extra["draft_ok"] = draft_ok
            if draft_errs:
                result.extra["draft_errors"] = draft_errs
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            draft = strip_problem_type(build_fallback_plan(schema, "Others"))
            draft_ok = False
            result.extra["draft_plan"] = draft
            result.extra["draft_ok"] = False
            result.extra["draft_errors"] = [str(e)]
            result.extra.setdefault("stage_fallbacks", []).append("draft_fallback")
        result.stages["draft"] = round(time.perf_counter() - t_draft, 3)

        qcl = int(getattr(retriever, "query_char_limit", None) or query_char_limit)
        fields = build_retrieval_fields(draft, query, query_char_limit=qcl)
        retrieval_query = build_retrieval_query(query, draft, query_char_limit=qcl)
        result.extra["retrieval_fields"] = fields
        result.extra["retrieval_query"] = retrieval_query[:500]

        t_ret = time.perf_counter()
        examples = []
        if retriever is not None:
            ret = retriever.retrieve(fields, exclude_id=iid, top_k=rag_k)
            examples = ret.example_plans()
            result.extra.update(ret.to_log_dict(retrieval_query))
        elif bm25_for_cls is not None:
            hits = bm25_for_cls.search(retrieval_query, top_k=rag_k, exclude_ids=[iid])
            examples = [m.get("data_plan_example") for _, m in hits if m.get("data_plan_example")]
            result.extra["hits_bm25"] = [
                {"score": s, "instance_id": m.get("instance_id")}
                for s, m in hits
            ]
            result.extra["refine_used_examples"] = [m.get("instance_id") for _, m in hits]
        result.stages["retrieve"] = round(time.perf_counter() - t_ret, 3)

        t_refine = time.perf_counter()
        try:
            plan, plan_calls, plan_errs = plan_refine(
                query,
                schema,
                runner,
                draft=draft,
                examples=examples,
                max_retries=max_planner_retries,
                prompt=prompts.get(
                    "data_planner_refine",
                    prompts.get("data_planner", ""),
                ),
            )
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            plan, plan_calls, plan_errs = None, [], [str(e)]
        result.stages["refine"] = round(time.perf_counter() - t_refine, 3)
        result.stages["data_planner"] = round(
            result.stages.get("draft", 0) + result.stages.get("refine", 0), 3
        )
        if draft and plan:
            result.extra["draft_to_final_changed"] = draft != plan
    else:
        t2 = time.perf_counter()
        try:
            plan, plan_calls, plan_errs = plan_data(
                query,
                schema,
                ptype or "Others",
                runner,
                bm25_for_cls,
                rag_k,
                iid,
                max_planner_retries,
                prompt=prompts.get("data_planner", ""),
            )
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            plan, plan_calls, plan_errs = None, [], [str(e)]
        if use_rag and bm25_for_cls is not None:
            hits = bm25_for_cls.search(query, top_k=rag_k, exclude_ids=[iid])
            examples = [m.get("data_plan_example") for _, m in hits if m.get("data_plan_example")]
            result.extra["hits_bm25"] = [
                {"score": s, "instance_id": m.get("instance_id")}
                for s, m in hits
            ]
            if plan is None or plan_errs:
                plan, plan_calls2, plan_errs = plan_refine(
                    query, schema, runner,
                    draft=None, examples=examples,
                    max_retries=max_planner_retries,
                    prompt=prompts.get("data_planner", ""),
                )
                plan_calls = plan_calls + plan_calls2
        result.stages["data_planner"] = round(time.perf_counter() - t2, 3)

    if not joint_done:
        result.calls.extend(plan_calls)
        result.data_plan = plan

        if plan is None or plan_errs:
            result.verifier_ok = False
            result.verifier_errors = plan_errs or ["planner failed"]
            result.plan_invalid = True
            if not never_abort:
                result.status = "plan_invalid"
                return result
            result.extra["llm_plan_errors"] = list(result.verifier_errors)
            plan = build_fallback_plan(schema, ptype)
            result.data_plan = plan
            result.extra["plan_fallback"] = True
            result.extra.setdefault("stage_fallbacks", []).append("plan_fallback")

        ok, verr = verify_data_plan(schema, plan)
        result.verifier_ok = ok
        result.verifier_errors = verr
        if not ok:
            result.plan_invalid = True
            if not never_abort:
                result.status = "plan_invalid"
                return result
            plan = build_fallback_plan(schema, "Others")
            plan.pop("row_filter", None)
            result.data_plan = plan
            ok, verr = verify_data_plan(schema, plan)
            result.verifier_ok = ok
            result.verifier_errors = verr
            result.extra["plan_fallback"] = True
            result.extra.setdefault("stage_fallbacks", []).append("plan_fallback")

        t3 = time.perf_counter()
        try:
            spec, spec_calls, spec_errs, modeler_meta = build_model_spec(
                query, plan, runner,
                prompt=prompts.get("modeler", ""),
                max_retries=max_modeler_retries,
            )
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            spec, constructable = _fallback_ir_for_plan(plan, ptype)
            spec_calls, spec_errs = [], [str(e)]
            modeler_meta = {
                "modeler_fallback": True,
                "modeler_retry_ok": False,
                "ir_unconstructable": not constructable,
            }
            result.extra.setdefault("stage_fallbacks", []).append("modeler_fallback")
        result.calls.extend(spec_calls)
        result.model_spec = spec
        result.stages["modeler"] = round(time.perf_counter() - t3, 3)
        if modeler_meta.get("modeler_retry_ok"):
            result.extra["modeler_retry_ok"] = True
        if modeler_meta.get("ir_unconstructable"):
            result.extra["ir_unconstructable"] = True
        if spec_errs:
            result.extra["model_spec_warnings"] = spec_errs
        if modeler_meta.get("modeler_fallback"):
            result.extra["modeler_fallback"] = True
            result.extra.setdefault("stage_fallbacks", []).append("modeler_fallback")

    # IR verification (always)
    if plan is not None and spec is not None:
        ok_ir, ir_e = verify_model_ir(plan, spec)
        result.ir_valid = ok_ir
        result.ir_errors = ir_e
        if not ok_ir:
            if not never_abort:
                result.status = "ir_invalid"
                return result
            spec, constructable = _fallback_ir_for_plan(plan, ptype)
            result.model_spec = spec
            ok_ir2, ir_e2 = verify_model_ir(plan, spec)
            result.ir_valid = ok_ir2
            result.ir_errors = ir_e2
            result.extra["ir_fallback"] = True
            result.extra.setdefault("stage_fallbacks", []).append("ir_fallback")
            if not constructable:
                result.extra["ir_unconstructable"] = True
        result.extra["unconsumed_model_fields"] = unconsumed_model_spec_fields(
            spec or {}, codegen_mode
        )
        result.extra["ir_consumed"] = True

    if plan is None:
        plan = build_fallback_plan(schema, ptype)
        result.data_plan = plan
    if spec is None:
        spec, constructable = _fallback_ir_for_plan(plan, ptype)
        result.model_spec = spec
        if not constructable:
            result.extra["ir_unconstructable"] = True

    t4 = time.perf_counter()
    ir_unconstructable = bool(result.extra.get("ir_unconstructable"))
    use_escape = _should_bare_escape(
        hybrid_escape=hybrid_escape,
        escape_on_unconstructable=escape_on_unconstructable,
        ir_unconstructable=ir_unconstructable,
    )
    sketch = None
    if isinstance(plan, dict) and isinstance(plan.get("model_sketch"), dict):
        sketch = plan.get("model_sketch")
    elif isinstance(result.extra.get("draft_plan"), dict):
        sketch = (result.extra.get("draft_plan") or {}).get("model_sketch")
    examples = result.extra.get("refine_used_examples") or result.extra.get("hits_reranked")

    if use_escape:
        try:
            code, bare_calls = run_bare(
                query,
                schema,
                runner,
                prompt=prompts.get("bare_codegen", ""),
                data_plan=plan,
                model_sketch=sketch if isinstance(sketch, dict) else None,
                structure_examples=examples if isinstance(examples, list) else None,
            )
            result.calls.extend(bare_calls)
            result.code = code
            result.status = "ok"
            result.extra["codegen_path"] = "bare_escape"
            result.extra.setdefault("stage_fallbacks", []).append("bare_escape")
        except Exception as e:  # noqa: BLE001
            result.extra["bare_escape_error"] = str(e)
            use_escape = False  # fall through to IR path

    if not use_escape or not result.code:
        try:
            result.code = render_code(
                "Others", schema, plan, spec, str(root).replace("\\", "/"),
                codegen_mode=codegen_mode,
            )
            result.status = "ok"
            result.extra.setdefault("codegen_path", "ir_recipes")
        except Exception as e:  # noqa: BLE001
            result.extra["codegen_error"] = str(e)
            if not never_abort:
                result.status = "codegen_failed"
            elif escape_on_codegen_fail and hybrid_escape:
                try:
                    code, bare_calls = run_bare(
                        query,
                        schema,
                        runner,
                        prompt=prompts.get("bare_codegen", ""),
                        data_plan=plan,
                        model_sketch=sketch if isinstance(sketch, dict) else None,
                    )
                    result.calls.extend(bare_calls)
                    result.code = code
                    result.status = "ok"
                    result.extra["codegen_path"] = "bare_escape_after_ir_fail"
                    result.extra.setdefault("stage_fallbacks", []).append("bare_escape")
                except Exception as bare_err:  # noqa: BLE001
                    result.code = stub_gurobi_code(str(root), f"codegen: {bare_err}")
                    result.extra["codegen_stub"] = True
                    result.extra.setdefault("stage_fallbacks", []).append("codegen_stub")
                    result.status = "ok"
            else:
                try:
                    fb_plan = build_fallback_plan(schema, "Others")
                    fb_ir, _ = _others_ir_from_plan(fb_plan)
                    result.code = render_code(
                        "Others", schema, fb_plan,
                        fb_ir, str(root).replace("\\", "/"),
                        codegen_mode=codegen_mode,
                    )
                    result.extra.setdefault("stage_fallbacks", []).append("codegen_fallback")
                except Exception as fallback_error:  # noqa: BLE001
                    result.code = stub_gurobi_code(str(root), f"codegen: {fallback_error}")
                    result.extra["codegen_stub"] = True
                    result.extra.setdefault("stage_fallbacks", []).append("codegen_stub")
                result.status = "ok"
    result.stages["codegen"] = round(time.perf_counter() - t4, 3)
    return result


def compute_rag_metrics(
    queries: List[dict],
    index: BM25Index,
    k: int,
) -> dict:
    """Recall@k and MRR for same-type retrieval on a split."""
    hits = 0
    mrr_sum = 0.0
    purity_sum = 0.0
    n = 0
    for row in queries:
        q = str(row.get("Query", ""))
        gold = normalize_problem_type(str(row.get("Problem Type", "")))
        iid = row.get("instance_id")
        results = index.search(q, top_k=k, exclude_ids=[iid])
        if not results:
            n += 1
            continue
        ranks = []
        types = []
        for rank, (_, meta) in enumerate(results, 1):
            pt = normalize_problem_type(str(meta.get("problem_type", "")))
            types.append(pt)
            if pt == gold:
                ranks.append(rank)
        if ranks:
            hits += 1
            mrr_sum += 1.0 / min(ranks)
        if types:
            purity_sum += sum(1 for t in types if t == gold) / len(types)
        n += 1
    return {
        "n": n,
        f"recall_at_{k}": hits / n if n else 0.0,
        "mrr": mrr_sum / n if n else 0.0,
        "type_purity": purity_sum / n if n else 0.0,
    }


def compute_retriever_metrics(
    queries: List[dict],
    retriever: Any,
    k: int,
    *,
    use_draft_query: bool = False,
) -> dict:
    """Evaluate retriever: MRR + binding/constraint overlap (no type labels)."""
    from .structure_fields import render_structure_fields  # noqa: WPS433

    hits = 0
    mrr_sum = 0.0
    bind_overlap_sum = 0.0
    n = 0
    for row in queries:
        iid = row.get("instance_id")
        q = str(row.get("Query", ""))
        gold_plan = label_model_data_plan(str(row.get("Label-model", ""))) or {}
        gold_ir = label_model_ir(str(row.get("Label-model", "")))
        gold_fields = render_structure_fields(q, gold_plan, gold_ir)
        gold_binds = set(str(gold_fields.get("bindings", "")).split(", "))
        if use_draft_query:
            try:
                schema = extract_schema(str(row.get("Dataset_address", "")))
                draft = strip_problem_type(build_heuristic_plan(schema, "Others"))
            except Exception:  # noqa: BLE001
                draft = {"tables": [], "bindings": {}}
            rq = build_retrieval_fields(draft, q)
        else:
            rq = build_retrieval_fields(None, q)
        ret = retriever.retrieve(rq, exclude_id=iid, top_k=k)
        results = ret.hits
        if not results:
            n += 1
            continue
        ranks = []
        overlaps = []
        for rank, h in enumerate(results, 1):
            sdoc = h.meta.get("structure_doc") or {}
            cand_b = set(str(sdoc.get("bindings", "")).split(", "))
            overlap = len(gold_binds & cand_b) / max(len(gold_binds), 1)
            overlaps.append(overlap)
            if overlap >= 0.5:
                ranks.append(rank)
        if ranks:
            hits += 1
            mrr_sum += 1.0 / min(ranks)
        if overlaps:
            bind_overlap_sum += max(overlaps)
        n += 1
    return {
        "n": n,
        "mode": getattr(retriever, "mode", ""),
        "use_draft_query": use_draft_query,
        f"recall_at_{k}": hits / n if n else 0.0,
        "mrr": mrr_sum / n if n else 0.0,
        "binding_overlap": bind_overlap_sum / n if n else 0.0,
    }