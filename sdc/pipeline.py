"""SDC pipeline: schema, BM25 RAG, planner, verifier, modeler, codegen."""

from __future__ import annotations

import json
import math
import os
import re
import sys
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

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def resolve_repo_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return (REPO_ROOT / rel).resolve()


# --------------------------------------------------------------------------- #
# Schema extraction
# --------------------------------------------------------------------------- #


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


# --------------------------------------------------------------------------- #
# BM25 (no external dependency)
# --------------------------------------------------------------------------- #


def _tokenize(text: str) -> List[str]:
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
    if family == "FLP" and len(files) >= 3:
        return {
            "problem_type": "FLP",
            "tables": [
                {"file_index": 0, "role": "demand"},
                {"file_index": 1, "role": "fixed"},
                {"file_index": 2, "role": "cost"},
            ],
            "bindings": {
                "demand_id": {"file_index": 0, "column": pick(0, "customer", "store", "Customer", "Customer ID")},
                "demand": {"file_index": 0, "column": pick(0, "demand", "Demand")},
                "facility_id": {
                    "file_index": 1,
                    "column": pick(1, "supplier", "facility", "warehouse", "Warehouse ID", "Unnamed: 0"),
                },
                "fixed_cost": {
                    "file_index": 1,
                    "column": pick(1, "fixed_costs", "fixed_cost", "Fixed_Cost", "cost"),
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
                "column": pick(0, "value", "revenue", "profit", "requirement", "cost", "price"),
            },
            "id_column": {
                "file_index": 0,
                "column": pick(0, "item", "product", "time", "id", "name"),
            },
        }
        if any("weight" in str(c).lower() for c in c0):
            bindings["weight"] = {"file_index": 0, "column": pick(0, "weight")}
        elif any("labor" in str(c).lower() or "resource" in str(c).lower() for c in c0):
            bindings["resource_use"] = {
                "file_index": 0,
                "column": pick(0, "labor", "resource", "usage"),
            }
        return {
            "problem_type": "Others",
            "tables": [{"file_index": 0, "role": "main"}],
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


def plan_example_from_row(row: dict) -> dict:
    """Derive a structure few-shot plan from a Train row's real CSV schema."""
    ptype = str(row.get("Problem Type", ""))
    try:
        schema = extract_schema(str(row.get("Dataset_address", "")))
        if schema.get("files") and not schema["files"][0].get("error"):
            return build_heuristic_plan(schema, ptype)
    except Exception:  # noqa: BLE001
        pass
    return example_data_plan(ptype)


def build_corpus_from_rows(
    rows: List[dict],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> BM25Index:
    """Build a BM25 corpus using the same tunable parameters as retrieval."""
    idx = BM25Index(k1=k1, b=b)
    for row in rows:
        text = " ".join([
            str(row.get("Query", "")),
            str(row.get("Problem Type", "")),
            str(row.get("Dataset_address", ""))[:200],
            str(row.get("Label-model", ""))[:500],
        ])
        idx.add(text, {
            "instance_id": row.get("instance_id"),
            "problem_type": row.get("Problem Type"),
            "query": row.get("Query"),
            "data_plan_example": plan_example_from_row(row),
        })
    idx.build()
    return idx


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #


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
    family = normalize_problem_type(plan.get("problem_type", ""))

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

    if family == "TP" and len(files) >= 3:
        roles = {t.get("role") for t in plan.get("tables", [])}
        if len(plan.get("tables", [])) < 3:
            errors.append("TP expects 3 tables in data_plan.tables")

    return len(errors) == 0, errors


# --------------------------------------------------------------------------- #
# LLM helpers
# --------------------------------------------------------------------------- #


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

    def _get_llm(self, role: str):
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
            return json.dumps(plan, indent=2)
        if role == "modeler":
            return json.dumps(default_model_spec("NRM"), indent=2)
        if role == "bare":
            return "```python\nimport gurobipy as gp\nprint('Optimal objective: 0.0')\n```"
        return "{}"


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #


def classify_instance(
    query: str,
    runner: LLMRunner,
    rag_index: Optional[BM25Index] = None,
    rag_k: int = 2,
    exclude_id: Any = None,
    prompt: str = "",
) -> Tuple[str, List[CallRecord], dict]:
    """BM25 + LLM classification."""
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
    user = f"Query:\n{query}\n\nRetrieved examples:\n{ctx or '(none)'}"
    text, rec = runner.invoke("classifier", prompt or runner.prompts.get("classifier", ""), user, "classification")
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


def build_retrieval_query(
    query: str,
    draft: Optional[dict],
    *,
    query_char_limit: int = 300,
) -> str:
    """Build a structure-aware retrieval query from a draft plan (no CSV values)."""
    draft = draft or {}
    ptype = draft.get("problem_type") or "Others"
    bindings = draft.get("bindings") or {}
    bind_parts = []
    for key, b in bindings.items():
        if isinstance(b, dict) and b.get("column"):
            bind_parts.append(f"{key}:{b['column']}")
    tables = draft.get("tables") or []
    roles = [str(t.get("role", "")) for t in tables if isinstance(t, dict)]
    sketch = draft.get("model_sketch") or {}
    constraints = sketch.get("constraints_brief") or draft.get("extra_constraints") or []
    if isinstance(constraints, list):
        constraints_s = ", ".join(str(c) for c in constraints[:8])
    else:
        constraints_s = str(constraints)[:200]
    sense = sketch.get("sense") or ""
    variables = sketch.get("variables") or ""
    q = str(query or "")[: max(0, int(query_char_limit))]
    return "\n".join(
        [
            f"Problem type: {ptype}",
            f"Query: {q}",
            f"Bindings: {', '.join(bind_parts) if bind_parts else '(none)'}",
            f"Tables: {', '.join(roles) if roles else '(none)'}",
            f"Constraints: {constraints_s or '(none)'}",
            f"Sense: {sense or '(unspecified)'}",
            f"Variables: {variables or '(unspecified)'}",
        ]
    )


def plan_draft(
    query: str,
    schema: dict,
    problem_type: str,
    runner: LLMRunner,
    prompt: str = "",
) -> Tuple[dict, List[CallRecord], bool, List[str]]:
    """Coarse modeling without retrieval examples (Agentic draft step)."""
    calls: List[CallRecord] = []
    sys_prompt = (
        prompt
        or runner.prompts.get("data_planner_draft")
        or runner.prompts.get("data_planner", "")
    )
    user = (
        f"Problem type: {problem_type}\nQuery:\n{query}\n\n"
        f"Schema:\n{schema_to_prompt(schema)}\n\n"
        "Produce a DRAFT data_plan JSON for retrieval. It may be imperfect.\n"
        "Optionally include model_sketch: {sense, variables, constraints_brief}."
    )
    text, rec = runner.invoke("data_planner", sys_prompt, user, "data_planner_draft")
    calls.append(rec)
    errors: List[str] = []
    draft: Optional[dict] = None
    try:
        draft = extract_json_block(text)
        draft["problem_type"] = normalize_problem_type(
            draft.get("problem_type") or problem_type
        )
        ok, errors = verify_data_plan(schema, draft)
        if ok:
            return draft, calls, True, []
    except Exception as e:  # noqa: BLE001
        errors = [str(e)]
    # Always return a usable draft for retrieval (never-abort friendly)
    fallback = build_fallback_plan(schema, problem_type)
    if draft and isinstance(draft.get("model_sketch"), dict):
        fallback["model_sketch"] = draft["model_sketch"]
    return fallback, calls, False, errors


def plan_refine(
    query: str,
    schema: dict,
    problem_type: str,
    runner: LLMRunner,
    *,
    draft: Optional[dict] = None,
    examples: Optional[List[dict]] = None,
    max_retries: int = 2,
    prompt: str = "",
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
    examples_json = json.dumps(
        examples if examples else [example_data_plan(problem_type)],
        indent=2,
        ensure_ascii=False,
    )
    draft_json = json.dumps(draft or {}, indent=2, ensure_ascii=False)

    for _attempt in range(max_retries + 1):
        user = (
            f"Problem type: {problem_type}\nQuery:\n{query}\n\n"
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


def build_model_spec(
    query: str,
    data_plan: dict,
    runner: LLMRunner,
    prompt: str = "",
) -> Tuple[dict, List[CallRecord], List[str]]:
    calls: List[CallRecord] = []
    sys_prompt = prompt or runner.prompts.get("modeler", "")
    user = f"Query:\n{query}\n\nValidated data_plan:\n{json.dumps(data_plan, indent=2)}"
    text, rec = runner.invoke("modeler", sys_prompt, user, "modeler")
    calls.append(rec)
    try:
        spec = extract_json_block(text)
        errs = validate_json_schema(spec, MODEL_SPEC_SCHEMA)
        if errs:
            return default_model_spec(data_plan.get("problem_type", "")), calls, errs
        return spec, calls, []
    except Exception as e:  # noqa: BLE001
        family = data_plan.get("problem_type", "Others")
        return default_model_spec(family), calls, [str(e)]


def run_bare(
    query: str,
    schema: dict,
    runner: LLMRunner,
    prompt: str = "",
) -> Tuple[str, List[CallRecord]]:
    sys_prompt = prompt or runner.prompts.get("bare_codegen", "")
    user = f"Query:\n{query}\n\nCSV Schema:\n{schema_to_prompt(schema)}"
    text, rec = runner.invoke("bare", sys_prompt, user, "bare_codegen")
    try:
        code = extract_python_block(text)
    except ValueError:
        code = text
    return code, [rec]


def run_sdc_pipeline(
    row: dict,
    runner: LLMRunner,
    *,
    oracle_type: bool = False,
    use_classification: bool = True,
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
) -> InstanceResult:
    """Full SDC path for one benchmark row.

    rag_mode:
      - legacy_bm25: Query → BM25 → single planner (original behavior)
      - agentic_bm25 / agentic_hybrid / agentic_hybrid_rerank:
        Draft → retrieve(draft query) → Refine
    """
    prompts = prompts or runner.prompts
    root = repo_root or REPO_ROOT
    iid = row.get("instance_id", row.get("index", -1))
    query = str(row.get("Query", ""))
    gold = str(row.get("Problem Type", ""))
    dataset = str(row.get("Dataset_address", ""))

    # Prefer unified retriever; fall back to bare BM25 index
    if retriever is not None:
        rag_mode = getattr(retriever, "mode", rag_mode) or rag_mode
        rag_k = int(getattr(retriever, "top_k", rag_k) or rag_k)
        bm25_for_cls = getattr(retriever, "bm25", None)
    else:
        bm25_for_cls = rag_index if use_rag else None

    agentic = rag_mode.startswith("agentic") and use_rag

    result = InstanceResult(instance_id=iid, query=query, gold_type=gold)
    result.extra["retrieval_mode"] = rag_mode if use_rag else "none"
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

    if oracle_type:
        result.predicted_type = normalize_problem_type(gold)
    elif use_classification:
        t1 = time.perf_counter()
        try:
            predicted, cls_calls, rag_meta = classify_instance(
                query,
                runner,
                bm25_for_cls if use_rag else None,
                rag_k,
                exclude_id=iid,
                prompt=prompts.get("classifier", ""),
            )
            result.calls.extend(cls_calls)
            result.predicted_type = normalize_problem_type(predicted)
            result.extra["classification_rag"] = rag_meta
            result.extra["classification_raw"] = predicted
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            result.predicted_type = normalize_problem_type(gold) or "Others"
            result.extra["classification_error"] = str(e)
            result.extra.setdefault("stage_fallbacks", []).append("classification_fallback")
        result.stages["classification"] = round(time.perf_counter() - t1, 3)
    else:
        result.predicted_type = normalize_problem_type(gold)

    ptype = result.predicted_type or normalize_problem_type(gold)

    draft: Optional[dict] = None
    retrieval_query = ""
    plan: Optional[dict] = None
    plan_calls: List[CallRecord] = []
    plan_errs: List[str] = []

    if agentic:
        # ---- Step A: Draft (no retrieval) ----
        t_draft = time.perf_counter()
        try:
            draft, draft_calls, draft_ok, draft_errs = plan_draft(
                query,
                schema,
                ptype,
                runner,
                prompt=prompts.get("data_planner_draft", ""),
            )
            result.calls.extend(draft_calls)
            result.extra["draft_plan"] = draft
            result.extra["draft_ok"] = draft_ok
            if draft_errs:
                result.extra["draft_errors"] = draft_errs
        except Exception as e:  # noqa: BLE001
            if not never_abort:
                raise
            draft = build_fallback_plan(schema, ptype)
            draft_ok = False
            result.extra["draft_plan"] = draft
            result.extra["draft_ok"] = False
            result.extra["draft_errors"] = [str(e)]
            result.extra.setdefault("stage_fallbacks", []).append("draft_fallback")
        result.stages["draft"] = round(time.perf_counter() - t_draft, 3)

        draft_type = normalize_problem_type(
            str((draft or {}).get("problem_type") or ptype)
        )
        retrieval_query = build_retrieval_query(
            query,
            draft,
            query_char_limit=int(
                (getattr(retriever, "query_char_limit", None) or query_char_limit)
            ),
        )
        result.extra["retrieval_query"] = retrieval_query[:500]

        # ---- Step B: Retrieve with draft query ----
        t_ret = time.perf_counter()
        examples: List[dict] = []
        if retriever is not None:
            ret = retriever.retrieve(
                retrieval_query,
                type_filter=draft_type,
                exclude_id=iid,
                top_k=rag_k,
            )
            examples = ret.example_plans()
            result.extra.update(ret.to_log_dict(retrieval_query))
        elif bm25_for_cls is not None:
            hits = bm25_for_cls.search(
                retrieval_query,
                top_k=rag_k,
                type_filter=draft_type,
                exclude_ids=[iid],
            )
            examples = [m.get("data_plan_example") for _, m in hits if m.get("data_plan_example")]
            result.extra["hits_bm25"] = [
                {"score": s, "instance_id": m.get("instance_id"), "problem_type": m.get("problem_type")}
                for s, m in hits
            ]
            result.extra["refine_used_examples"] = [m.get("instance_id") for _, m in hits]
        result.stages["retrieve"] = round(time.perf_counter() - t_ret, 3)

        # ---- Step C: Refine ----
        t_refine = time.perf_counter()
        try:
            plan, plan_calls, plan_errs = plan_refine(
                query,
                schema,
                ptype,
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
        # Optional draft→final edit signal
        if draft and plan:
            result.extra["draft_to_final_changed"] = draft != plan
    else:
        # ---- Legacy: Query → BM25 → single planner ----
        t2 = time.perf_counter()
        try:
            plan, plan_calls, plan_errs = plan_data(
                query,
                schema,
                ptype,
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
        result.stages["data_planner"] = round(time.perf_counter() - t2, 3)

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
        # A plan without filters is more robust against LLM-selected empty subsets.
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
        spec, spec_calls, spec_errs = build_model_spec(
            query, plan, runner, prompt=prompts.get("modeler", "")
        )
    except Exception as e:  # noqa: BLE001
        if not never_abort:
            raise
        spec, spec_calls, spec_errs = default_model_spec(ptype), [], [str(e)]
        result.extra.setdefault("stage_fallbacks", []).append("modeler_fallback")
    result.calls.extend(spec_calls)
    result.model_spec = spec
    result.stages["modeler"] = round(time.perf_counter() - t3, 3)
    if spec_errs:
        result.extra["model_spec_warnings"] = spec_errs
        if never_abort:
            result.extra.setdefault("stage_fallbacks", []).append("modeler_fallback")

    t4 = time.perf_counter()
    try:
        result.code = render_code(
            ptype, schema, plan, spec, str(root).replace("\\", "/")
        )
        result.status = "ok"
    except Exception as e:  # noqa: BLE001
        result.extra["codegen_error"] = str(e)
        if not never_abort:
            result.status = "codegen_failed"
        else:
            try:
                result.code = render_code(
                    "Others", schema, build_fallback_plan(schema, "Others"),
                    default_model_spec("Others"), str(root).replace("\\", "/"),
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
    """Evaluate a HybridRetriever with optional draft-style queries."""
    hits = 0
    mrr_sum = 0.0
    purity_sum = 0.0
    n = 0
    for row in queries:
        gold = normalize_problem_type(str(row.get("Problem Type", "")))
        iid = row.get("instance_id")
        q = str(row.get("Query", ""))
        if use_draft_query:
            try:
                schema = extract_schema(str(row.get("Dataset_address", "")))
                draft = build_heuristic_plan(schema, gold)
            except Exception:  # noqa: BLE001
                draft = {"problem_type": gold, "tables": [], "bindings": {}}
            q = build_retrieval_query(q, draft)
        ret = retriever.retrieve(q, type_filter=gold, exclude_id=iid, top_k=k)
        results = ret.hits
        if not results:
            n += 1
            continue
        ranks = []
        types = []
        for rank, h in enumerate(results, 1):
            pt = normalize_problem_type(str(h.meta.get("problem_type", "")))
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
        "mode": getattr(retriever, "mode", ""),
        "use_draft_query": use_draft_query,
        f"recall_at_{k}": hits / n if n else 0.0,
        "mrr": mrr_sum / n if n else 0.0,
        "type_purity": purity_sum / n if n else 0.0,
    }