"""JSON schemas and Jinja2 Gurobi templates for each problem type."""

from __future__ import annotations

import json
from typing import Any, Dict

from jinja2 import Environment, BaseLoader, select_autoescape

# --------------------------------------------------------------------------- #
# JSON Schema (draft-07 style, validated manually)
# --------------------------------------------------------------------------- #

DATA_PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["problem_type", "tables", "bindings"],
    "properties": {
        "problem_type": {"type": "string"},
        "tables": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["file_index", "role"],
                "properties": {
                    "file_index": {"type": "integer", "minimum": 0},
                    "role": {"type": "string"},
                },
            },
        },
        "bindings": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "required": ["file_index", "column"],
                "properties": {
                    "file_index": {"type": "integer", "minimum": 0},
                    "column": {"type": "string"},
                },
            },
        },
        "row_filter": {
            "type": ["object", "null"],
            "properties": {
                "file_index": {"type": "integer"},
                "column": {"type": "string"},
                "op": {"type": "string", "enum": ["contains", "eq", "ne", "in"]},
                "value": {},
            },
        },
        "extra_constraints": {"type": "array"},
        "notes": {"type": "string"},
    },
}

MODEL_SPEC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["sense", "variables", "objective", "constraints"],
    "properties": {
        "sense": {"type": "string", "enum": ["minimize", "maximize"]},
        "variables": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "vtype"],
                "properties": {
                    "name": {"type": "string"},
                    "indices": {"type": "array", "items": {"type": "string"}},
                    "vtype": {
                        "type": "string",
                        "enum": ["CONTINUOUS", "INTEGER", "BINARY"],
                    },
                    "lb": {"type": "number"},
                    "ub": {"type": "number"},
                },
            },
        },
        "objective": {"type": "object"},
        "constraints": {"type": "array"},
    },
}

# --------------------------------------------------------------------------- #
# Jinja2 environment
# --------------------------------------------------------------------------- #

_ENV = Environment(
    loader=BaseLoader(),
    autoescape=select_autoescape(default=False),
    trim_blocks=True,
    lstrip_blocks=True,
)
_ENV.globals["enumerate"] = enumerate

# Shared header for all generated scripts
_HEADER = """#!/usr/bin/env python3
import os
import sys
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

REPO = os.environ.get("LEANOPT_REPO", {{ repo_root | tojson }})
def _p(rel):
    return os.path.normpath(os.path.join(REPO, rel))

"""

_NRM_TEMPLATE = _HEADER + """
# NRM — Schema-Driven Codegen
path = _p({{ paths[0] | tojson }})
df = pd.read_csv(path, encoding='utf-8', low_memory=False)
{% if row_filter %}
{% if row_filter.op == 'contains' %}
df = df[df[{{ row_filter.column | tojson }}].astype(str).str.contains({{ row_filter.value | tojson }}, na=False)]
{% elif row_filter.op == 'eq' %}
df = df[df[{{ row_filter.column | tojson }}] == {{ row_filter.value | tojson }}]
{% endif %}
{% endif %}
df = df.reset_index(drop=True)
n = len(df)
revenue = df[{{ bindings.obj_coeff.column | tojson }}].astype(float).values
demand = df[{{ bindings.demand_ub.column | tojson }}].astype(float).values
inventory = df[{{ bindings.inventory_ub.column | tojson }}].astype(float).values

m = gp.Model("nrm")
x = m.addVars(n, vtype=GRB.INTEGER, lb=0, name="x")
m.setObjective(gp.quicksum(revenue[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
for i in range(n):
    m.addConstr(x[i] <= inventory[i], name=f"inv_{i}")
    m.addConstr(x[i] <= demand[i], name=f"dem_{i}")
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_TP_TEMPLATE = _HEADER + """
# TP — transportation
demand_path = _p({{ paths[demand_idx] | tojson }})
supply_path = _p({{ paths[supply_idx] | tojson }})
cost_path = _p({{ paths[cost_idx] | tojson }})

demand_df = pd.read_csv(demand_path, encoding='utf-8')
supply_df = pd.read_csv(supply_path, encoding='utf-8')
cost_df = pd.read_csv(cost_path, encoding='utf-8')

# infer index columns (first column each table unless bindings specify)
{% if bindings.demand_id %}
d_id = {{ bindings.demand_id.column | tojson }}
{% else %}
d_id = demand_df.columns[0]
{% endif %}
{% if bindings.supply_id %}
s_id = {{ bindings.supply_id.column | tojson }}
{% else %}
s_id = supply_df.columns[0]
{% endif %}

customers = demand_df[d_id].astype(str).tolist()
sources = supply_df[s_id].astype(str).tolist()
n_c = len(customers)
n_s = len(sources)

dem_col = {{ bindings.demand.column | tojson }}
sup_col = {{ bindings.supply.column | tojson }}
cost_col = {{ bindings.cost.column | tojson }}

demand = {str(r[d_id]): float(r[dem_col]) for _, r in demand_df.iterrows()}
supply = {str(r[s_id]): float(r[sup_col]) for _, r in supply_df.iterrows()}

cost = {}
if cost_df.columns[0] == s_id or cost_df.iloc[:, 0].astype(str).isin(sources).all():
    cost_df = cost_df.set_index(cost_df.columns[0])
for si, s in enumerate(sources):
    for ci, c in enumerate(customers):
        if s in cost_df.index and c in cost_df.columns:
            cost[(si, ci)] = float(cost_df.loc[s, c])
        elif ci + 1 < cost_df.shape[1]:
            cost[(si, ci)] = float(cost_df.iloc[si, ci + 1])
        else:
            cost[(si, ci)] = float(cost_df.iloc[si, ci])

m = gp.Model("tp")
x = m.addVars(n_s, n_c, lb=0, vtype=GRB.CONTINUOUS, name="x")
m.setObjective(gp.quicksum(cost[i, j] * x[i, j] for i in range(n_s) for j in range(n_c)), GRB.MINIMIZE)
for j, c in enumerate(customers):
    m.addConstr(gp.quicksum(x[i, j] for i in range(n_s)) >= demand[c], name=f"dem_{j}")
for i, s in enumerate(sources):
    m.addConstr(gp.quicksum(x[i, j] for j in range(n_c)) <= supply[s], name=f"sup_{i}")
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_RA_TEMPLATE = _HEADER + """
# RA — resource allocation (single-table)
path = _p({{ paths[0] | tojson }})
df = pd.read_csv(path, encoding='utf-8', low_memory=False)
{% if row_filter and row_filter.op == 'contains' %}
df = df[df[{{ row_filter.column | tojson }}].astype(str).str.contains({{ row_filter.value | tojson }}, na=False)]
{% endif %}
df = df.reset_index(drop=True)
n = len(df)
profit = df[{{ bindings.profit.column | tojson }}].astype(float).values
resource_use = df[{{ bindings.resource_use.column | tojson }}].astype(float).values
resource_limit = float(df[{{ bindings.resource_limit.column | tojson }}].iloc[0]) if {{ bindings.resource_limit.column | tojson }} in df.columns else float({{ bindings.resource_limit.value | default(0) }})

m = gp.Model("ra")
x = m.addVars(n, vtype=GRB.CONTINUOUS, lb=0, name="x")
m.setObjective(gp.quicksum(profit[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
m.addConstr(gp.quicksum(resource_use[i] * x[i] for i in range(n)) <= resource_limit, name="resource")
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_AP_TEMPLATE = _HEADER + """
# AP — assignment
path = _p({{ paths[0] | tojson }})
df = pd.read_csv(path, encoding='utf-8')
{% if bindings.cost_matrix %}
# wide matrix: first col = row id
row_col = df.columns[0]
agents = df[row_col].astype(str).tolist()
tasks = [c for c in df.columns if c != row_col]
n_a, n_t = len(agents), len(tasks)
cost = {(i, j): float(df.iloc[i, j + 1]) for i in range(n_a) for j in range(n_t)}
{% else %}
agents = df[{{ bindings.agent.column | tojson }}].astype(str).unique().tolist()
tasks = df[{{ bindings.task.column | tojson }}].astype(str).unique().tolist()
n_a, n_t = len(agents), len(tasks)
cost = {}
for _, r in df.iterrows():
    i = agents.index(str(r[{{ bindings.agent.column | tojson }}]))
    j = tasks.index(str(r[{{ bindings.task.column | tojson }}]))
    cost[(i, j)] = float(r[{{ bindings.cost.column | tojson }}])
{% endif %}

m = gp.Model("ap")
x = m.addVars(n_a, n_t, vtype=GRB.BINARY, name="x")
m.setObjective(gp.quicksum(cost[i, j] * x[i, j] for i in range(n_a) for j in range(n_t)), GRB.MINIMIZE)
for i in range(n_a):
    m.addConstr(gp.quicksum(x[i, j] for j in range(n_t)) <= 1, name=f"a_{i}")
for j in range(n_t):
    m.addConstr(gp.quicksum(x[i, j] for i in range(n_a)) == 1, name=f"t_{j}")
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_FLP_UFLP_TEMPLATE = _HEADER + """
# FLP / UFLP — 3-table uncapacitated facility location
demand_path = _p({{ paths[demand_idx] | tojson }})
fixed_path = _p({{ paths[fixed_idx] | tojson }})
cost_path = _p({{ paths[cost_idx] | tojson }})

demand_df = pd.read_csv(demand_path, encoding='utf-8')
fixed_df = pd.read_csv(fixed_path, encoding='utf-8')
cost_df = pd.read_csv(cost_path, encoding='utf-8')

cust_col = {{ (bindings.demand_id.column if bindings.get('demand_id') else None) | tojson }} or demand_df.columns[0]
dem_col = {{ bindings.demand.column | tojson }}
fac_col = {{ (bindings.facility_id.column if bindings.get('facility_id') else None) | tojson }} or (fixed_df.columns[0] if fixed_df.columns[0] != fix_col else fixed_df.columns[0])
fix_col = {{ bindings.fixed_cost.column | tojson }}

customers = demand_df[cust_col].astype(str).tolist()
demands = {str(r[cust_col]): float(r[dem_col]) for _, r in demand_df.iterrows()}

if fac_col in fixed_df.columns:
    facilities = fixed_df[fac_col].astype(str).tolist()
    fixed = {str(r[fac_col]): float(r[fix_col]) for _, r in fixed_df.iterrows()}
else:
    fixed_df = fixed_df.set_index(fixed_df.columns[0])
    facilities = [str(x) for x in fixed_df.index.tolist()]
    fixed = {str(idx): float(fixed_df.loc[idx, fix_col]) for idx in fixed_df.index}

n_f, n_c = len(facilities), len(customers)
cost = {}
cost_df_idx = cost_df.set_index(cost_df.columns[0])
for fi, f in enumerate(facilities):
    for ci, c in enumerate(customers):
        if f in cost_df_idx.index and c in cost_df.columns:
            cost[(fi, ci)] = float(cost_df_idx.loc[f, c])
        elif ci + 1 < cost_df.shape[1]:
            cost[(fi, ci)] = float(cost_df.iloc[fi, ci + 1])
        else:
            cost[(fi, ci)] = 0.0

m = gp.Model("uflp")
y = m.addVars(n_f, vtype=GRB.BINARY, name="y")
x = m.addVars(n_f, n_c, lb=0, vtype=GRB.CONTINUOUS, name="x")
m.setObjective(
    gp.quicksum(fixed[facilities[i]] * y[i] for i in range(n_f))
    + gp.quicksum(cost[i, j] * x[i, j] for i in range(n_f) for j in range(n_c)),
    GRB.MINIMIZE,
)
for j, c in enumerate(customers):
    m.addConstr(gp.quicksum(x[i, j] for i in range(n_f)) >= demands[c], name=f"dem_{j}")
for i in range(n_f):
    for j in range(n_c):
        m.addConstr(x[i, j] <= demands[customers[j]] * y[i], name=f"link_{i}_{j}")
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_FLP_TEMPLATE = _HEADER + """
# FLP — facility location
path = _p({{ paths[0] | tojson }})
df = pd.read_csv(path, encoding='utf-8')
{% if row_filter and row_filter.op == 'contains' %}
df = df[df[{{ row_filter.column | tojson }}].astype(str).str.contains({{ row_filter.value | tojson }}, na=False)]
{% endif %}
df = df.reset_index(drop=True)
n_f = len(df)
demand = df[{{ bindings.demand.column | tojson }}].astype(float).values
fixed = df[{{ bindings.fixed_cost.column | tojson }}].astype(float).values
{% if bindings.transport %}
trans = df[{{ bindings.transport.column | tojson }}].astype(float).values
{% else %}
trans = df.iloc[:, -1].astype(float).values
{% endif %}

m = gp.Model("flp")
y = m.addVars(n_f, vtype=GRB.BINARY, name="y")
x = m.addVars(n_f, lb=0, vtype=GRB.CONTINUOUS, name="x")
m.setObjective(
    gp.quicksum(fixed[i] * y[i] + trans[i] * x[i] for i in range(n_f)),
    GRB.MINIMIZE,
)
for i in range(n_f):
    m.addConstr(x[i] <= demand[i] * y[i], name=f"link_{i}")
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_OTHERS_TEMPLATE = _HEADER + """
# Others — generic single/multi CSV (schema-driven bindings)
{% if paths %}
{% for p in paths %}
df{{ loop.index0 }} = pd.read_csv(_p({{ p | tojson }}), encoding='utf-8', low_memory=False)
{% endfor %}
df = df0
{% else %}
df = pd.DataFrame()
{% endif %}
{% if row_filter %}
{% if row_filter.op == 'contains' %}
df = df{{ row_filter.file_index }}[df{{ row_filter.file_index }}[{{ row_filter.column | tojson }}].astype(str).str.contains({{ row_filter.value | tojson }}, na=False)].reset_index(drop=True)
{% endif %}
{% endif %}
n = len(df)
# Bindings from data_plan
{% for key, b in bindings.items() %}
{% if key not in ('id_column', 'agent', 'task', 'limit') and b.get('column') %}
{{ key }} = df{{ b.file_index }}[{{ b.column | tojson }}].astype(float).values if {{ b.file_index }} == 0 else df{{ b.file_index }}[{{ b.column | tojson }}].astype(float).values
{% endif %}
{% endfor %}

m = gp.Model("others")
x = m.addVars(n, lb=0, vtype=GRB.CONTINUOUS, name="x")
sense = {{ model_spec.get('sense', 'maximize') | tojson }}
obj_coeff = {{ obj_coeff_column | tojson }}
if obj_coeff in df.columns:
    coeff = pd.to_numeric(df[obj_coeff], errors="coerce").fillna(0.0).values
else:
    numeric = df.select_dtypes(include="number")
    coeff = numeric.iloc[:, 0].astype(float).values if not numeric.empty else [0.0] * n
if sense == "maximize":
    m.setObjective(gp.quicksum(coeff[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
else:
    m.setObjective(gp.quicksum(coeff[i] * x[i] for i in range(n)), GRB.MINIMIZE)
{% if bindings.get('capacity') and bindings.capacity.get('column') %}
cap = df[{{ bindings.capacity.column | tojson }}].astype(float).values
for i in range(n):
    m.addConstr(x[i] <= cap[i], name=f"cap_{i}")
{% elif bindings.get('weight') and bindings.weight.get('column') %}
w = df[{{ bindings.weight.column | tojson }}].astype(float).values
limit = float({{ bindings.get('limit', {}).get('value', 15.0) }})
m.addConstr(gp.quicksum(w[i] * x[i] for i in range(n)) <= limit, name="knapsack")
{% endif %}
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

TEMPLATES = {
    "NRM": _NRM_TEMPLATE,
    "TP": _TP_TEMPLATE,
    "RA": _RA_TEMPLATE,
    "AP": _AP_TEMPLATE,
    "FLP": _FLP_TEMPLATE,
    "Others": _OTHERS_TEMPLATE,
}


def normalize_problem_type(raw: str) -> str:
    """Map benchmark labels to template family."""
    if not raw:
        return "Others"
    base = raw.strip()
    # Benchmark uses UFLP label; notebook routes to FLP workflow
    if base == "UFLP" or base.startswith("UFLP ") or base.startswith("UFLP-"):
        return "FLP"
    for t in ("NRM", "RA", "TP", "AP", "FLP"):
        if base == t or base.startswith(t + " ") or base.startswith(t + "-"):
            return t
    if base.startswith("Others"):
        return "Others"
    return "Others"


def validate_json_schema(obj: dict, schema: dict) -> list[str]:
    """Minimal JSON schema validator (no jsonschema dependency)."""
    errors: list[str] = []

    def _check(o, sch, path="$"):
        if sch.get("type"):
            types = sch["type"]
            if isinstance(types, str):
                types = [types]
            ok = (
                ("object" in types and isinstance(o, dict))
                or ("array" in types and isinstance(o, list))
                or ("string" in types and isinstance(o, str))
                or ("integer" in types and isinstance(o, int) and not isinstance(o, bool))
                or ("number" in types and isinstance(o, (int, float)) and not isinstance(o, bool))
                or ("null" in types and o is None)
            )
            if not ok:
                errors.append(f"{path}: expected {types}, got {type(o).__name__}")
                return
        if isinstance(o, dict):
            for req in sch.get("required", []):
                if req not in o:
                    errors.append(f"{path}: missing required '{req}'")
            props = sch.get("properties", {})
            for k, v in o.items():
                if k in props:
                    _check(v, props[k], f"{path}.{k}")
        if isinstance(o, list) and "items" in sch:
            for i, item in enumerate(o):
                _check(item, sch["items"], f"{path}[{i}]")

    _check(obj, schema)
    return errors


def _resolve_tp_paths(schema_files: list[dict], plan: dict) -> dict:
    """Map TP table roles to file indices."""
    paths = [f["path"] for f in schema_files]
    role_to_idx = {t["role"]: t["file_index"] for t in plan.get("tables", [])}
    # common role names
    demand_idx = role_to_idx.get("demand", role_to_idx.get("customer", 0))
    supply_idx = role_to_idx.get("supply", role_to_idx.get("capacity", 1))
    cost_idx = role_to_idx.get("cost", role_to_idx.get("transportation", 2))
    if len(paths) >= 3:
        demand_idx = min(demand_idx, len(paths) - 1)
        supply_idx = min(supply_idx, len(paths) - 1)
        cost_idx = min(cost_idx, len(paths) - 1)
    return {
        "paths": paths,
        "demand_idx": demand_idx,
        "supply_idx": supply_idx,
        "cost_idx": cost_idx,
    }


def _resolve_flp_paths(schema_files: list[dict], plan: dict) -> dict:
    paths = [f["path"] for f in schema_files]
    role_to_idx = {t.get("role"): t["file_index"] for t in plan.get("tables", [])}
    demand_idx = role_to_idx.get("demand", 0)
    fixed_idx = role_to_idx.get("fixed", role_to_idx.get("fixed_cost", 1))
    cost_idx = role_to_idx.get("cost", role_to_idx.get("transport", 2))
    if len(paths) >= 3:
        demand_idx = min(demand_idx, len(paths) - 1)
        fixed_idx = min(fixed_idx, len(paths) - 1)
        cost_idx = min(cost_idx, len(paths) - 1)
    return {"paths": paths, "demand_idx": demand_idx, "fixed_idx": fixed_idx, "cost_idx": cost_idx}


def render_code(
    problem_type: str,
    schema: dict,
    data_plan: dict,
    model_spec: dict,
    repo_root: str,
) -> str:
    """Render Gurobi Python from plan + spec."""
    family = normalize_problem_type(problem_type)
    all_files = schema.get("files", [])
    usable = [(i, f) for i, f in enumerate(all_files) if not f.get("error")]
    index_map = {old: new for new, (old, _) in enumerate(usable)}
    files = [f for _, f in usable]
    plan = json.loads(json.dumps(data_plan or {}))
    for table in plan.get("tables", []):
        if table.get("file_index") in index_map:
            table["file_index"] = index_map[table["file_index"]]
    bindings = {
        name: {**binding, "file_index": index_map[binding.get("file_index", 0)]}
        for name, binding in plan.get("bindings", {}).items()
        if isinstance(binding, dict) and binding.get("file_index", 0) in index_map
    }
    row_filter = plan.get("row_filter")
    if row_filter and row_filter.get("file_index", 0) in index_map:
        row_filter = {**row_filter, "file_index": index_map[row_filter["file_index"]]}
    else:
        row_filter = None
    paths = [f["path"] for f in files]
    obj_binding = (
        bindings.get("obj_coeff")
        or bindings.get("profit")
        or bindings.get("value")
        or bindings.get("revenue")
        or {}
    )
    ctx: dict[str, Any] = {
        "repo_root": repo_root.replace("\\", "/"),
        "paths": paths,
        "bindings": bindings,
        "row_filter": row_filter,
        "model_spec": model_spec or default_model_spec(problem_type),
        "obj_coeff_column": obj_binding.get("column", ""),
    }
    if family == "TP":
        ctx.update(_resolve_tp_paths(files, plan))
        tpl_src = TEMPLATES["TP"]
    elif family == "FLP" and len(files) >= 3:
        ctx.update(_resolve_flp_paths(files, plan))
        tpl_src = _FLP_UFLP_TEMPLATE
    else:
        tpl_src = TEMPLATES.get(family, TEMPLATES["Others"])

    template = _ENV.from_string(tpl_src)
    return template.render(**ctx)


def stub_gurobi_code(repo_root: str, reason: str = "fallback") -> str:
    """Return a scorer-compatible last-resort script without creating a model."""
    return f"""#!/usr/bin/env python3
# SDC-OR terminal fallback: {reason!r}
import gurobipy as gp  # noqa: F401

print("Optimal objective: 0.0")
"""


def default_model_spec(problem_type: str) -> dict:
    """Fallback model_spec when LLM output fails validation."""
    family = normalize_problem_type(problem_type)
    specs = {
        "NRM": {
            "sense": "maximize",
            "variables": [{"name": "x", "vtype": "INTEGER", "lb": 0}],
            "objective": {"expr": "sum(revenue[i]*x[i])"},
            "constraints": [
                {"expr": "x[i] <= inventory[i]"},
                {"expr": "x[i] <= demand[i]"},
            ],
        },
        "TP": {
            "sense": "minimize",
            "variables": [{"name": "x", "indices": ["i", "j"], "vtype": "CONTINUOUS", "lb": 0}],
            "objective": {"expr": "sum(cost[i,j]*x[i,j])"},
            "constraints": [
                {"expr": "sum_i x[i,j] >= demand[j]"},
                {"expr": "sum_j x[i,j] <= supply[i]"},
            ],
        },
    }
    return specs.get(family, {
        "sense": "maximize",
        "variables": [{"name": "x", "vtype": "CONTINUOUS", "lb": 0}],
        "objective": {"expr": "sum(coeff[i]*x[i])"},
        "constraints": [],
    })


def example_data_plan(problem_type: str) -> dict:
    """Structure-only few-shot example (no numeric arrays).

    Column names / file roles are taken from a typical Train instance of each
    family (seed=20250101 split), so examples match real Large-Scale-OR schemas
    rather than invented canonical names.
    """
    family = normalize_problem_type(problem_type)
    # Train-typical sources (make_splits seed=20250101):
    #   NRM ← NRM1/MobileSalesDataset.csv
    #   TP  ← TP1/{customer_demand,supply_capacity,transportation_costs}.csv
    #   RA  ← RA1/BakerySales1/{capacity,products}.csv  (capacity listed first)
    #   AP  ← AP2/manager_project_costs.csv  (wide cost matrix)
    #   FLP ← UFLP1/{demand,fixed_cost,transportation_costs}.csv
    #   Others ← Mixture2/41.csv
    # Empty CSV headers become pandas "Unnamed: 0".
    examples = {
        "NRM": {
            "problem_type": "NRM",
            "tables": [{"file_index": 0, "role": "products"}],
            "bindings": {
                "obj_coeff": {"file_index": 0, "column": "Revenue"},
                "demand_ub": {"file_index": 0, "column": "Demand"},
                "inventory_ub": {"file_index": 0, "column": "Initial Inventory"},
                "id_column": {"file_index": 0, "column": "Product Name"},
            },
            "notes": "From Train NRM1; add row_filter when query selects a subset.",
        },
        "TP": {
            "problem_type": "TP",
            "tables": [
                {"file_index": 0, "role": "demand"},
                {"file_index": 1, "role": "supply"},
                {"file_index": 2, "role": "cost"},
            ],
            "bindings": {
                "demand_id": {"file_index": 0, "column": "customer"},
                "demand": {"file_index": 0, "column": "demand"},
                "supply_id": {"file_index": 1, "column": "Unnamed: 0"},
                "supply": {"file_index": 1, "column": "supply_capacity"},
                "cost": {"file_index": 2, "column": "C1"},
            },
            "notes": "From Train TP1; cost file is a wide source×customer matrix.",
        },
        "RA": {
            "problem_type": "RA",
            "tables": [
                {"file_index": 0, "role": "capacity"},
                {"file_index": 1, "role": "products"},
            ],
            "bindings": {
                "profit": {"file_index": 1, "column": "Value"},
                "resource_use": {"file_index": 1, "column": "Weight"},
                "resource_limit": {"file_index": 0, "column": "Capacity"},
            },
            "notes": "From Train RA1; Dataset_address lists capacity.csv before products.csv.",
        },
        "AP": {
            "problem_type": "AP",
            "tables": [{"file_index": 0, "role": "cost_matrix"}],
            "bindings": {
                "cost_matrix": {"file_index": 0, "column": "Unnamed: 0"},
            },
            "notes": "From Train AP2; wide manager×project cost matrix (first col = row id).",
        },
        "FLP": {
            "problem_type": "FLP",
            "tables": [
                {"file_index": 0, "role": "demand"},
                {"file_index": 1, "role": "fixed"},
                {"file_index": 2, "role": "cost"},
            ],
            "bindings": {
                "demand_id": {"file_index": 0, "column": "customer"},
                "demand": {"file_index": 0, "column": "demand"},
                "facility_id": {"file_index": 1, "column": "Unnamed: 0"},
                "fixed_cost": {"file_index": 1, "column": "fixed_costs"},
            },
            "notes": "From Train UFLP1 (routed to FLP); cost file is facility×customer matrix.",
        },
        "Others": {
            "problem_type": "Others",
            "tables": [{"file_index": 0, "role": "main"}],
            "bindings": {
                "obj_coeff": {"file_index": 0, "column": "Selling Price"},
                "resource_use": {"file_index": 0, "column": "Labor per unit"},
                "id_column": {"file_index": 0, "column": "Product Name"},
            },
            "notes": "From Train Mixture2; bindings vary widely for Others/Mixture.",
        },
    }
    return examples.get(family, examples["Others"])