"""Val metrics: per-type rates and geometric means (Cls*, Plan*, Obj*)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def geometric_mean(values: Sequence[float], eps: float = 1e-6) -> float:
    """Geom mean with optional smoothing: exp(mean(log(v+eps))) - eps."""
    vals = [float(v) for v in values]
    if not vals:
        return 0.0
    logs = [math.log(max(v, 0.0) + eps) for v in vals]
    return float(math.exp(sum(logs) / len(logs)) - eps)


def compute_val_type_metrics(
    rows: List[dict],
    per_row: List[dict],
    *,
    eps: float = 1e-6,
) -> dict:
    """Aggregate cls/plan/obj(/ir) rates by type, then geometric means.

    per_row[i] keys: cls (0/1), plan (0/1), obj (0/1), ir (0/1 optional)
    Types missing from Val are skipped (neither 0 nor fabricated).
    """
    by_type: Dict[str, List[dict]] = defaultdict(list)
    for row, scores in zip(rows, per_row):
        from .templates import normalize_problem_type

        t = normalize_problem_type(str(row.get("Problem Type", "")))
        by_type[t].append(scores)

    T_val = sorted(by_type.keys())
    n_by_type = {t: len(by_type[t]) for t in T_val}
    cls_bar: Dict[str, float] = {}
    plan_bar: Dict[str, float] = {}
    obj_bar: Dict[str, float] = {}
    ir_bar: Dict[str, float] = {}

    for t in T_val:
        items = by_type[t]
        n = len(items) or 1
        cls_bar[t] = sum(float(x.get("cls", 0)) for x in items) / n
        plan_bar[t] = sum(float(x.get("plan", 0)) for x in items) / n
        obj_bar[t] = sum(float(x.get("obj", 0)) for x in items) / n
        ir_bar[t] = sum(float(x.get("ir", 0)) for x in items) / n

    cls_star = geometric_mean([cls_bar[t] for t in T_val], eps=eps) if T_val else 0.0
    plan_star = geometric_mean([plan_bar[t] for t in T_val], eps=eps) if T_val else 0.0
    obj_star = geometric_mean([obj_bar[t] for t in T_val], eps=eps) if T_val else 0.0
    ir_star = geometric_mean([ir_bar[t] for t in T_val], eps=eps) if T_val else 0.0

    return {
        "T_val": T_val,
        "n_by_type": n_by_type,
        "cls_bar_by_type": cls_bar,
        "plan_bar_by_type": plan_bar,
        "obj_bar_by_type": obj_bar,
        "ir_bar_by_type": ir_bar,
        "cls_star": cls_star,
        "plan_star": plan_star,
        "obj_star": obj_star,
        "ir_star": ir_star,
        "fitness": obj_star,
        "n_instances": len(rows),
    }
