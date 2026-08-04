"""Gurobi objective scoring shared by evolve fitness and formal score runs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = REPO_ROOT / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from score_runs import (  # noqa: E402
    clean_code,
    data_dir_for,
    parse_gold,
    solve_anywhere,
)


def score_generated_code(
    code: str,
    gold_objective: Any,
    dataset_address: str = "",
    *,
    tol: float = 1.0e-4,
    time_limit: float = 120.0,
) -> Dict[str, Any]:
    """Run generated gurobipy code and compare ObjVal to ground truth.

    Matches ``vendor/score_runs.py`` semantics: relative tolerance
    ``|obj - gold| <= tol * max(1, |gold|)``.
    """
    gold_val = parse_gold(gold_objective)
    cleaned = clean_code(code or "")
    if not cleaned.strip():
        return {
            "correct": 0 if gold_val is not None else None,
            "objective": None,
            "gold": gold_val,
            "error": "no code",
            "ok": False,
        }

    rec = {"dataset_address": dataset_address or ""}
    result = solve_anywhere(cleaned, time_limit, data_dir_for(rec))
    obj = result.get("objective")
    correct: Optional[int]
    if gold_val is not None and obj is not None:
        correct = int(abs(float(obj) - gold_val) <= tol * max(1.0, abs(gold_val)))
    elif gold_val is not None:
        correct = 0
    else:
        correct = None

    return {
        "correct": correct,
        "objective": obj,
        "gold": gold_val,
        "error": result.get("error"),
        "ok": bool(result.get("ok")),
        "solver_status": result.get("status"),
        "workdir_used": result.get("workdir_used"),
        "solve_runtime_s": result.get("runtime_s"),
    }
