"""Closed-set model_ir to Gurobi code generation."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jinja2 import Environment, BaseLoader, select_autoescape

# Recipe catalog (closed set)

KNOWN_RECIPES = frozenset({
    "per_index_ub",
    "weighted_sum_le",
    "weighted_sum_ge",
    "sum_le",
    "sum_eq",
    "cardinality_eq",
    "shift_cover_ge",
    "transport_demand_ge",
    "transport_supply_le",
    "assign_row_le",
    "assign_col_eq",
    "facility_demand_ge",
    "facility_link",
})

RECIPE_DOCS = {
    "per_index_ub": "x[i] <= ub_binding[i] for each i (needs ub binding name)",
    "weighted_sum_le": "sum(w[i]*x[i]) <= limit (weight binding + optional limit_binding or limit_value)",
    "weighted_sum_ge": "sum(w[i]*x[i]) >= limit (weight binding + optional limit_binding or limit_value)",
    "sum_le": "sum(x[i]) <= limit_value",
    "sum_eq": "sum(x[i]) == limit_value",
    "cardinality_eq": "sum(x[i]) == k (binary/integer selection of exactly k)",
    "shift_cover_ge": "for each demand index t: sum overlapping shift vars >= demand[t]",
    "transport_demand_ge": "sum_i x[i,j] >= demand[j]",
    "transport_supply_le": "sum_j x[i,j] <= supply[i]",
    "assign_row_le": "sum_j x[i,j] <= 1 for each agent i",
    "assign_col_eq": "sum_i x[i,j] == 1 for each task j",
    "facility_demand_ge": "sum_i x[i,j] >= demand[j]",
    "facility_link": "x[i,j] <= demand[j]*y[i]",
}

_VTYPE_ALIASES = {
    "CONTINUOUS": "CONTINUOUS",
    "CONTINUOUS".lower(): "CONTINUOUS",
    "C": "CONTINUOUS",
    "CONT": "CONTINUOUS",
    "FLOAT": "CONTINUOUS",
    "REAL": "CONTINUOUS",
    "INTEGER": "INTEGER",
    "INTEGER".lower(): "INTEGER",
    "INT": "INTEGER",
    "I": "INTEGER",
    "BINARY": "BINARY",
    "BINARY".lower(): "BINARY",
    "BIN": "BINARY",
    "BOOL": "BINARY",
    "BOOLEAN": "BINARY",
    "B": "BINARY",
}


def canonicalize_vtype(raw: Any, default: str = "CONTINUOUS") -> str:
    """Map LLM/alias vtypes to GRB-safe CONTINUOUS|INTEGER|BINARY."""
    fallback = default if default in ("CONTINUOUS", "INTEGER", "BINARY") else "CONTINUOUS"
    if raw is None:
        return fallback
    key = str(raw).strip()
    if not key:
        return fallback
    mapped = _VTYPE_ALIASES.get(key) or _VTYPE_ALIASES.get(key.upper()) or _VTYPE_ALIASES.get(key.lower())
    return mapped or fallback


def _grb_vtype_filter(raw: Any, default: str = "CONTINUOUS") -> str:
    """Jinja filter: emit a safe GRB attribute name (never lowercase)."""
    return canonicalize_vtype(raw, default=default)


_ENV = Environment(
    loader=BaseLoader(),
    autoescape=select_autoescape(default=False),
    trim_blocks=True,
    lstrip_blocks=True,
)
_ENV.filters["grb_vtype"] = _grb_vtype_filter

MODEL_IR_SCHEMA: Dict[str, Any] = {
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
        "objective": {
            "type": "object",
            "properties": {
                "coeff_binding": {"type": "string"},
                "expr": {"type": "string"},
            },
        },
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "recipe": {"type": "string"},
                    "ub_binding": {"type": "string"},
                    "weight_binding": {"type": "string"},
                    "limit_binding": {"type": "string"},
                    "limit_value": {"type": "number"},
                    "expr": {"type": "string"},
                },
            },
        },
    },
}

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

# NRM IR template: sense/vtype/constraints driven by model_ir
_NRM_IR_TEMPLATE = _HEADER + """
# NRM — IR-driven Schema-Driven Codegen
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
{% set obj_b = ir.objective.get('coeff_binding', 'obj_coeff') %}
coeff = df[{{ bindings[obj_b].column | tojson }}].astype(float).values
{% for c in ir.constraints %}
{% if c.recipe == 'per_index_ub' and c.get('ub_binding') and bindings.get(c.ub_binding) %}
{{ c.ub_binding }} = df[{{ bindings[c.ub_binding].column | tojson }}].astype(float).values
{% elif c.recipe == 'weighted_sum_le' and c.get('weight_binding') and bindings.get(c.weight_binding) %}
{{ c.weight_binding }} = df[{{ bindings[c.weight_binding].column | tojson }}].astype(float).values
{% if c.get('limit_binding') and bindings.get(c.limit_binding) %}
_limit_{{ loop.index0 }} = float(df[{{ bindings[c.limit_binding].column | tojson }}].iloc[0])
{% endif %}
{% elif c.recipe == 'weighted_sum_ge' and c.get('weight_binding') and bindings.get(c.weight_binding) %}
{{ c.weight_binding }} = df[{{ bindings[c.weight_binding].column | tojson }}].astype(float).values
{% if c.get('limit_binding') and bindings.get(c.limit_binding) %}
_limit_{{ loop.index0 }} = float(df[{{ bindings[c.limit_binding].column | tojson }}].iloc[0])
{% endif %}
{% endif %}
{% endfor %}

m = gp.Model("nrm_ir")
_vtype = GRB.{{ (ir.variables[0].get('vtype', 'INTEGER') if ir.variables else 'INTEGER') | grb_vtype('INTEGER') }}
x = m.addVars(n, vtype=_vtype, lb={{ ir.variables[0].get('lb', 0) }}, name="x")
{% if ir.sense == 'minimize' %}
m.setObjective(gp.quicksum(coeff[i] * x[i] for i in range(n)), GRB.MINIMIZE)
{% else %}
m.setObjective(gp.quicksum(coeff[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
{% endif %}
{% for c in ir.constraints %}
{% if c.recipe == 'per_index_ub' and c.get('ub_binding') %}
for i in range(n):
    m.addConstr(x[i] <= {{ c.ub_binding }}[i], name="ub_{{ c.ub_binding }}_%d" % i)
{% elif c.recipe == 'weighted_sum_le' and c.get('weight_binding') %}
{% if c.get('limit_binding') %}
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) <= _limit_{{ loop.index0 }}, name="wsum_{{ loop.index0 }}")
{% else %}
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) <= {{ c.get('limit_value', 0) }}, name="wsum_{{ loop.index0 }}")
{% endif %}
{% elif c.recipe == 'weighted_sum_ge' and c.get('weight_binding') %}
{% if c.get('limit_binding') %}
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) >= _limit_{{ loop.index0 }}, name="wsum_ge_{{ loop.index0 }}")
{% else %}
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) >= {{ c.get('limit_value', 0) }}, name="wsum_ge_{{ loop.index0 }}")
{% endif %}
{% elif c.recipe == 'sum_le' %}
m.addConstr(gp.quicksum(x[i] for i in range(n)) <= {{ c.get('limit_value', 0) }}, name="sum_le_{{ loop.index0 }}")
{% elif c.recipe in ('sum_eq', 'cardinality_eq') %}
m.addConstr(gp.quicksum(x[i] for i in range(n)) == {{ c.get('limit_value', 0) }}, name="sum_eq_{{ loop.index0 }}")
{% endif %}
{% endfor %}
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

# Generic Others / single-table IR compiler
_GENERIC_IR_TEMPLATE = _HEADER + """
# Generic IR Codegen (Others / single-table families)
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
df = df{{ row_filter.file_index | default(0) }}[df{{ row_filter.file_index | default(0) }}[{{ row_filter.column | tojson }}].astype(str).str.contains({{ row_filter.value | tojson }}, na=False)].reset_index(drop=True)
{% elif row_filter.op == 'eq' %}
df = df{{ row_filter.file_index | default(0) }}[df{{ row_filter.file_index | default(0) }}[{{ row_filter.column | tojson }}] == {{ row_filter.value | tojson }}].reset_index(drop=True)
{% endif %}
{% endif %}
n = len(df)
{% for key, b in bindings.items() %}
{% if key not in ('id_column', 'agent', 'task', 'limit', 'cost_matrix') and b.get('column') is not none %}
{% set fi = b.get('file_index', 0) %}
{{ key }} = df{{ fi }}[{{ b.column | tojson }}].astype(float).values
{% endif %}
{% endfor %}

{% set obj_b = ir.objective.get('coeff_binding') or 'obj_coeff' %}
{% if bindings.get(obj_b) and bindings[obj_b].get('column') %}
coeff = df{{ bindings[obj_b].get('file_index', 0) }}[{{ bindings[obj_b].column | tojson }}].astype(float).values
{% elif obj_coeff_column %}
if {{ obj_coeff_column | tojson }} in df.columns:
    coeff = pd.to_numeric(df[{{ obj_coeff_column | tojson }}], errors="coerce").fillna(0.0).values
else:
    numeric = df.select_dtypes(include="number")
    coeff = numeric.iloc[:, 0].astype(float).values if not numeric.empty else [0.0] * n
{% else %}
numeric = df.select_dtypes(include="number")
coeff = numeric.iloc[:, 0].astype(float).values if not numeric.empty else [0.0] * n
{% endif %}

m = gp.Model("generic_ir")
{% set vt = (ir.variables[0].get('vtype', 'CONTINUOUS') if ir.variables else 'CONTINUOUS') %}
_vtype = GRB.{{ vt | grb_vtype }}
x = m.addVars(n, lb={{ (ir.variables[0].get('lb', 0) if ir.variables else 0) }}, vtype=_vtype, name="x")
{% if ir.sense == 'minimize' %}
m.setObjective(gp.quicksum(coeff[i] * x[i] for i in range(n)), GRB.MINIMIZE)
{% else %}
m.setObjective(gp.quicksum(coeff[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
{% endif %}
{% for c in ir.constraints %}
{% if c.recipe == 'per_index_ub' and c.get('ub_binding') %}
for i in range(n):
    m.addConstr(x[i] <= {{ c.ub_binding }}[i], name="ub_{{ loop.index0 }}_%d" % i)
{% elif c.recipe == 'weighted_sum_le' and c.get('weight_binding') %}
{% if c.get('limit_binding') and bindings.get(c.limit_binding) %}
_lim{{ loop.index0 }} = float(df{{ bindings[c.limit_binding].get('file_index', 0) }}[{{ bindings[c.limit_binding].column | tojson }}].iloc[0])
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) <= _lim{{ loop.index0 }}, name="wsum_{{ loop.index0 }}")
{% else %}
{% set lim_v = c.get('limit_value', 0) %}
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) <= float({{ lim_v if lim_v is not none else 0 }}), name="wsum_{{ loop.index0 }}")
{% endif %}
{% elif c.recipe == 'weighted_sum_ge' and c.get('weight_binding') %}
{% if c.get('limit_binding') and bindings.get(c.limit_binding) %}
_lim{{ loop.index0 }} = float(df{{ bindings[c.limit_binding].get('file_index', 0) }}[{{ bindings[c.limit_binding].column | tojson }}].iloc[0])
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) >= _lim{{ loop.index0 }}, name="wsum_ge_{{ loop.index0 }}")
{% else %}
{% set lim_v = c.get('limit_value', 0) %}
m.addConstr(gp.quicksum({{ c.weight_binding }}[i] * x[i] for i in range(n)) >= float({{ lim_v if lim_v is not none else 0 }}), name="wsum_ge_{{ loop.index0 }}")
{% endif %}
{% elif c.recipe == 'sum_le' %}
m.addConstr(gp.quicksum(x[i] for i in range(n)) <= {{ c.get('limit_value', 0) }}, name="sum_le_{{ loop.index0 }}")
{% elif c.recipe in ('sum_eq', 'cardinality_eq') %}
m.addConstr(gp.quicksum(x[i] for i in range(n)) == {{ c.get('limit_value', 0) }}, name="sum_eq_{{ loop.index0 }}")
{% elif c.recipe == 'shift_cover_ge' and c.get('demand_binding') and c.get('cover_binding') %}
# Row-wise cover: each demand row t covered by shifts indicated in cover matrix binding
_demand = {{ c.demand_binding }}
_cover = {{ c.cover_binding }}
_n_t = len(_demand) if hasattr(_demand, '__len__') else n
for t in range(min(_n_t, n if hasattr(_cover, '__len__') else _n_t)):
    m.addConstr(
        gp.quicksum(float(_cover[t][i] if hasattr(_cover[t], '__len__') else _cover[i]) * x[i] for i in range(n))
        >= float(_demand[t]),
        name="cover_%d" % t,
    )
{% endif %}
{% endfor %}
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

# TP IR: keep table skeleton; constraints from recipes
_TP_IR_TEMPLATE = _HEADER + """
# TP — IR-driven transportation (family skeleton + recipes)
demand_path = _p({{ paths[demand_idx] | tojson }})
supply_path = _p({{ paths[supply_idx] | tojson }})
cost_path = _p({{ paths[cost_idx] | tojson }})

demand_df = pd.read_csv(demand_path, encoding='utf-8')
supply_df = pd.read_csv(supply_path, encoding='utf-8')
cost_df = pd.read_csv(cost_path, encoding='utf-8')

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

m = gp.Model("tp_ir")
{% set vt = (ir.variables[0].get('vtype', 'CONTINUOUS') if ir.variables else 'CONTINUOUS') %}
x = m.addVars(n_s, n_c, lb=0, vtype=GRB.{{ vt | grb_vtype }}, name="x")
{% if ir.sense == 'maximize' %}
m.setObjective(gp.quicksum(cost[i, j] * x[i, j] for i in range(n_s) for j in range(n_c)), GRB.MAXIMIZE)
{% else %}
m.setObjective(gp.quicksum(cost[i, j] * x[i, j] for i in range(n_s) for j in range(n_c)), GRB.MINIMIZE)
{% endif %}
{% for c in ir.constraints %}
{% if c.recipe == 'transport_demand_ge' %}
for j, cname in enumerate(customers):
    m.addConstr(gp.quicksum(x[i, j] for i in range(n_s)) >= demand[cname], name=f"dem_{{ '{' }}j{{ '}' }}")
{% elif c.recipe == 'transport_supply_le' %}
for i, sname in enumerate(sources):
    m.addConstr(gp.quicksum(x[i, j] for j in range(n_c)) <= supply[sname], name=f"sup_{{ '{' }}i{{ '}' }}")
{% endif %}
{% endfor %}
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""



_AP_IR_TEMPLATE = _HEADER + """
# AP — IR-driven assignment
path = _p({{ paths[0] | tojson }})
df = pd.read_csv(path, encoding='utf-8')
{% if bindings.cost_matrix %}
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

m = gp.Model("ap_ir")
x = m.addVars(n_a, n_t, vtype=GRB.BINARY, name="x")
{% if ir.sense == 'maximize' %}
m.setObjective(gp.quicksum(cost[i, j] * x[i, j] for i in range(n_a) for j in range(n_t)), GRB.MAXIMIZE)
{% else %}
m.setObjective(gp.quicksum(cost[i, j] * x[i, j] for i in range(n_a) for j in range(n_t)), GRB.MINIMIZE)
{% endif %}
{% for c in ir.constraints %}
{% if c.recipe == 'assign_row_le' %}
for i in range(n_a):
    m.addConstr(gp.quicksum(x[i, j] for j in range(n_t)) <= 1, name=f"a_{{ '{' }}i{{ '}' }}")
{% elif c.recipe == 'assign_col_eq' %}
for j in range(n_t):
    m.addConstr(gp.quicksum(x[i, j] for i in range(n_a)) == 1, name=f"t_{{ '{' }}j{{ '}' }}")
{% endif %}
{% endfor %}
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""

_FLP_IR_TEMPLATE = _HEADER + """
# FLP/UFLP — IR-driven 3-table facility location
demand_path = _p({{ paths[demand_idx] | tojson }})
fixed_path = _p({{ paths[fixed_idx] | tojson }})
cost_path = _p({{ paths[cost_idx] | tojson }})

demand_df = pd.read_csv(demand_path, encoding='utf-8')
fixed_df = pd.read_csv(fixed_path, encoding='utf-8')
cost_df = pd.read_csv(cost_path, encoding='utf-8')

cust_col = {{ (bindings.demand_id.column if bindings.get('demand_id') else None) | tojson }} or demand_df.columns[0]
dem_col = {{ bindings.demand.column | tojson }}
fac_col = {{ (bindings.facility_id.column if bindings.get('facility_id') else None) | tojson }} or fixed_df.columns[0]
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

m = gp.Model("flp_ir")
y = m.addVars(n_f, vtype=GRB.BINARY, name="y")
x = m.addVars(n_f, n_c, lb=0, vtype=GRB.CONTINUOUS, name="x")
{% if ir.sense == 'maximize' %}
m.setObjective(
    gp.quicksum(fixed[facilities[i]] * y[i] for i in range(n_f))
    + gp.quicksum(cost[i, j] * x[i, j] for i in range(n_f) for j in range(n_c)),
    GRB.MAXIMIZE,
)
{% else %}
m.setObjective(
    gp.quicksum(fixed[facilities[i]] * y[i] for i in range(n_f))
    + gp.quicksum(cost[i, j] * x[i, j] for i in range(n_f) for j in range(n_c)),
    GRB.MINIMIZE,
)
{% endif %}
{% for c in ir.constraints %}
{% if c.recipe == 'facility_demand_ge' %}
for j, cname in enumerate(customers):
    m.addConstr(gp.quicksum(x[i, j] for i in range(n_f)) >= demands[cname], name=f"dem_{{ '{' }}j{{ '}' }}")
{% elif c.recipe == 'facility_link' %}
for i in range(n_f):
    for j in range(n_c):
        m.addConstr(x[i, j] <= demands[customers[j]] * y[i], name=f"link_{{ '{' }}i{{ '}' }}_{{ '{' }}j{{ '}' }}")
{% endif %}
{% endfor %}
m.setParam("OutputFlag", 0)
m.optimize()
if m.Status == GRB.OPTIMAL:
    print(f"Optimal objective: {m.ObjVal}")
else:
    print(f"Solver status: {m.Status}")
    sys.exit(1)
"""


def default_model_ir(problem_type: str) -> dict:
    """Canonical IR equivalent to legacy hard-coded templates."""
    from .templates import normalize_problem_type

    family = normalize_problem_type(problem_type)
    specs = {
        "NRM": {
            "sense": "maximize",
            "variables": [{"name": "x", "vtype": "INTEGER", "lb": 0}],
            "objective": {"coeff_binding": "obj_coeff"},
            "constraints": [
                {"recipe": "per_index_ub", "ub_binding": "inventory_ub"},
                {"recipe": "per_index_ub", "ub_binding": "demand_ub"},
            ],
        },
        "TP": {
            "sense": "minimize",
            "variables": [{"name": "x", "indices": ["i", "j"], "vtype": "CONTINUOUS", "lb": 0}],
            "objective": {"coeff_binding": "cost"},
            "constraints": [
                {"recipe": "transport_demand_ge"},
                {"recipe": "transport_supply_le"},
            ],
        },
        "RA": {
            "sense": "maximize",
            "variables": [{"name": "x", "vtype": "CONTINUOUS", "lb": 0}],
            "objective": {"coeff_binding": "profit"},
            "constraints": [
                {
                    "recipe": "weighted_sum_le",
                    "weight_binding": "resource_use",
                    "limit_binding": "resource_limit",
                },
            ],
        },
        "AP": {
            "sense": "minimize",
            "variables": [{"name": "x", "indices": ["i", "j"], "vtype": "BINARY"}],
            "objective": {"coeff_binding": "cost"},
            "constraints": [
                {"recipe": "assign_row_le"},
                {"recipe": "assign_col_eq"},
            ],
        },
        "FLP": {
            "sense": "minimize",
            "variables": [
                {"name": "y", "indices": ["i"], "vtype": "BINARY"},
                {"name": "x", "indices": ["i", "j"], "vtype": "CONTINUOUS", "lb": 0},
            ],
            "objective": {"coeff_binding": "fixed_cost"},
            "constraints": [
                {"recipe": "facility_demand_ge"},
                {"recipe": "facility_link"},
            ],
        },
        "Others": {
            "sense": "maximize",
            "variables": [{"name": "x", "vtype": "CONTINUOUS", "lb": 0}],
            "objective": {"coeff_binding": "obj_coeff"},
            "constraints": [],
        },
    }
    return json.loads(json.dumps(specs.get(family, specs["Others"])))


def normalize_model_ir(spec: Optional[dict], problem_type: str = "") -> dict:
    """Upgrade legacy model_spec (expr strings) into recipe IR when possible."""
    if not spec:
        return default_model_ir(problem_type)
    out = json.loads(json.dumps(spec))
    # Ensure objective has coeff_binding
    obj = out.setdefault("objective", {})
    if "coeff_binding" not in obj:
        # Infer from common expr / leave empty for family defaults
        expr = str(obj.get("expr", ""))
        for name in ("obj_coeff", "profit", "revenue", "value", "cost"):
            if name in expr:
                obj["coeff_binding"] = name
                break
        if "coeff_binding" not in obj:
            defaults = default_model_ir(problem_type)
            obj["coeff_binding"] = defaults["objective"].get("coeff_binding", "obj_coeff")

    # Convert legacy expr constraints → recipes when recognizable; else keep if already recipes
    new_constraints: List[dict] = []
    for c in out.get("constraints") or []:
        if not isinstance(c, dict):
            continue
        if c.get("recipe"):
            new_constraints.append(c)
            continue
        expr = str(c.get("expr", "")).lower()
        if "inventory" in expr:
            new_constraints.append({"recipe": "per_index_ub", "ub_binding": "inventory_ub"})
        elif "demand" in expr and "<=" in expr and "sum" not in expr:
            new_constraints.append({"recipe": "per_index_ub", "ub_binding": "demand_ub"})
        elif "resource" in expr or "weight" in expr:
            new_constraints.append({
                "recipe": "weighted_sum_le",
                "weight_binding": "resource_use",
                "limit_binding": "resource_limit",
            })
        elif "sum_i" in expr and "demand" in expr:
            new_constraints.append({"recipe": "transport_demand_ge"})
        elif "sum_j" in expr and "supply" in expr:
            new_constraints.append({"recipe": "transport_supply_le"})
        elif "agent" in expr or "sum_j x" in expr:
            new_constraints.append({"recipe": "assign_row_le"})
        elif "task" in expr or "sum_i x" in expr:
            new_constraints.append({"recipe": "assign_col_eq"})
        elif "link" in expr or ("y[i]" in expr and "x[i" in expr):
            new_constraints.append({"recipe": "facility_link"})
        elif "demand" in expr and "sum" in expr:
            new_constraints.append({"recipe": "facility_demand_ge"})
        # else: drop free-form expr (fail-closed later if empty when required)

    if not new_constraints and not (out.get("constraints") or []):
        # Empty constraints OK for Others; for typed families use defaults
        from .templates import normalize_problem_type
        if normalize_problem_type(problem_type) not in ("Others", ""):
            new_constraints = default_model_ir(problem_type)["constraints"]
    elif not new_constraints and out.get("constraints"):
        # Had constraints but none mapped — fill defaults for typed families
        from .templates import normalize_problem_type
        fam = normalize_problem_type(problem_type)
        if fam in ("NRM", "TP", "RA", "AP", "FLP"):
            new_constraints = default_model_ir(problem_type)["constraints"]

    out["constraints"] = new_constraints
    out.setdefault("sense", default_model_ir(problem_type)["sense"])
    out.setdefault("variables", default_model_ir(problem_type)["variables"])
    # Enforce GRB-safe vtype enums (LLM often emits lowercase "continuous").
    defaults = default_model_ir(problem_type)
    default_vars = defaults.get("variables") or [{"vtype": "CONTINUOUS"}]
    fixed_vars: List[dict] = []
    for i, var in enumerate(out.get("variables") or []):
        if not isinstance(var, dict):
            continue
        v = dict(var)
        fallback = "CONTINUOUS"
        if i < len(default_vars) and isinstance(default_vars[i], dict):
            fallback = str(default_vars[i].get("vtype") or "CONTINUOUS")
        v["vtype"] = canonicalize_vtype(v.get("vtype"), default=fallback)
        fixed_vars.append(v)
    if not fixed_vars:
        fixed_vars = json.loads(json.dumps(default_vars))
    out["variables"] = fixed_vars
    sense = str(out.get("sense") or "").strip().lower()
    if sense in ("minimize", "maximize"):
        out["sense"] = sense
    return out


def verify_model_ir(
    data_plan: dict,
    model_ir: dict,
    *,
    require_recipes: bool = True,
) -> Tuple[bool, List[str]]:
    """Validate IR: known recipes + binding references exist in data_plan."""
    errors: List[str] = []
    if not isinstance(model_ir, dict):
        return False, ["model_ir must be an object"]
    if model_ir.get("sense") not in ("minimize", "maximize"):
        errors.append("sense must be minimize or maximize")
    variables = model_ir.get("variables")
    if not isinstance(variables, list) or not variables:
        errors.append("variables must be a non-empty array")
    bindings = (data_plan or {}).get("bindings") or {}
    obj = model_ir.get("objective") or {}
    coeff = obj.get("coeff_binding")
    if coeff:
        if not isinstance(coeff, str):
            errors.append(
                f"objective.coeff_binding must be a binding name string, got {type(coeff).__name__}"
            )
        elif coeff not in bindings and coeff not in ("cost", "cost_matrix"):
            errors.append(f"objective.coeff_binding '{coeff}' not in data_plan.bindings")

    for i, c in enumerate(model_ir.get("constraints") or []):
        if not isinstance(c, dict):
            errors.append(f"constraints[{i}]: must be object")
            continue
        recipe = c.get("recipe")
        if not recipe:
            if require_recipes:
                errors.append(f"constraints[{i}]: missing recipe (free expr not allowed)")
            continue
        if recipe not in KNOWN_RECIPES:
            errors.append(f"constraints[{i}]: unknown recipe '{recipe}'")
            continue
        for key in ("ub_binding", "weight_binding", "limit_binding", "demand_binding", "cover_binding"):
            bname = c.get(key)
            if not bname:
                continue
            if not isinstance(bname, str):
                errors.append(
                    f"constraints[{i}].{key} must be a binding name string, got {type(bname).__name__}"
                )
                continue
            if bname not in bindings:
                errors.append(f"constraints[{i}].{key} '{bname}' not in data_plan.bindings")
        if recipe in ("weighted_sum_le", "weighted_sum_ge") and not c.get("weight_binding"):
            errors.append(f"constraints[{i}]: {recipe} requires weight_binding")
        if recipe in ("sum_eq", "cardinality_eq", "sum_le") and c.get("limit_value") is None and not c.get("limit_binding"):
            if recipe != "sum_le" or c.get("limit_value") is None:
                # sum_le may use 0; cardinality/sum_eq should declare a limit
                if recipe in ("sum_eq", "cardinality_eq") and c.get("limit_value") is None:
                    errors.append(f"constraints[{i}]: {recipe} requires limit_value")
        if recipe == "shift_cover_ge" and not (c.get("demand_binding") and c.get("cover_binding")):
            errors.append(f"constraints[{i}]: shift_cover_ge requires demand_binding and cover_binding")
    return (len(errors) == 0), errors


def unconsumed_model_spec_fields(model_spec: dict, codegen_mode: str = "ir_recipes") -> List[str]:
    """Debug helper: list fields not consumed by current codegen path."""
    unused: List[str] = []
    if codegen_mode == "legacy_template":
        # Legacy only uses sense on Others; constraints/variables unused for typed families
        unused.append("constraints (legacy typed templates hard-code constraints)")
        unused.append("variables (legacy typed templates hard-code vtype)")
        unused.append("objective.expr (legacy uses bindings only)")
    else:
        for c in model_spec.get("constraints") or []:
            if isinstance(c, dict) and c.get("expr") and not c.get("recipe"):
                unused.append(f"constraint.expr={c.get('expr')!r} (not a recipe)")
    return unused


def render_ir_code(
    problem_type: str,
    schema: dict,
    data_plan: dict,
    model_ir: dict,
    repo_root: str,
    *,
    path_ctx: Optional[dict] = None,
) -> str:
    """Render Gurobi code from executable model_ir."""
    from .templates import normalize_problem_type

    family = normalize_problem_type(problem_type)
    ir = normalize_model_ir(model_ir, problem_type)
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
        bindings.get(ir.get("objective", {}).get("coeff_binding", ""))
        or bindings.get("obj_coeff")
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
        "ir": ir,
        "model_spec": ir,  # alias for templates that still read model_spec
        "obj_coeff_column": obj_binding.get("column", "") if isinstance(obj_binding, dict) else "",
    }
    if path_ctx:
        ctx.update(path_ctx)

    if family == "NRM":
        tpl = _NRM_IR_TEMPLATE
    elif family == "TP":
        tpl = _TP_IR_TEMPLATE
    elif family == "AP":
        tpl = _AP_IR_TEMPLATE
    elif family == "FLP" and len(files) >= 3:
        tpl = _FLP_IR_TEMPLATE
    elif family == "RA":
        tpl = _GENERIC_IR_TEMPLATE
    else:
        # Others + single-table FLP fallback
        tpl = _GENERIC_IR_TEMPLATE

    return _ENV.from_string(tpl).render(**ctx)
