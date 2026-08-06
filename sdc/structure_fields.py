"""Isomorphic structure fields for multi-field RAG (query / bindings / constraints)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

STRUCTURE_FIELD_NAMES = ("query", "bindings", "constraints")


def _binding_parts(bindings: dict) -> List[str]:
    parts: List[str] = []
    for key, b in (bindings or {}).items():
        if isinstance(b, dict) and b.get("column"):
            parts.append(f"{key}:{b['column']}")
    return parts


def _constraint_parts(model_ir: Optional[dict], draft: Optional[dict] = None) -> List[str]:
    parts: List[str] = []
    ir = model_ir or {}
    for c in ir.get("constraints") or []:
        if not isinstance(c, dict):
            continue
        recipe = c.get("recipe")
        if not recipe:
            continue
        args = []
        for k, v in c.items():
            if k == "recipe":
                continue
            if isinstance(v, str):
                args.append(v)
        parts.append(f"{recipe}({','.join(args)})" if args else str(recipe))
    if parts:
        return parts
    sketch = (draft or {}).get("model_sketch") or {}
    brief = sketch.get("constraints_brief") or draft.get("extra_constraints") or []
    if isinstance(brief, list):
        return [str(x) for x in brief[:12]]
    if brief:
        return [str(brief)[:200]]
    return []


def render_structure_fields(
    query: str,
    data_plan: Optional[dict],
    model_ir: Optional[dict] = None,
    *,
    query_char_limit: int = 300,
) -> dict:
    """Build isomorphic {query, bindings, constraints} from gold or draft artifacts."""
    plan = data_plan or {}
    q = str(query or "")[: max(0, int(query_char_limit))]
    bindings_s = ", ".join(_binding_parts(plan.get("bindings") or {})) or "(none)"
    constraints_s = "; ".join(_constraint_parts(model_ir, draft=plan)) or "(none)"
    return {
        "query": q,
        "bindings": bindings_s,
        "constraints": constraints_s,
    }


def build_retrieval_fields(
    draft: Optional[dict],
    query: str,
    *,
    query_char_limit: int = 300,
) -> dict:
    """Query-side fields from plan_draft (same shape as corpus structure_doc)."""
    draft = draft or {}
    sketch = draft.get("model_sketch") if isinstance(draft.get("model_sketch"), dict) else {}
    pseudo_ir = {}
    if sketch:
        pseudo_ir = {
            "sense": sketch.get("sense"),
            "constraints": [
                {"recipe": str(c).split("(")[0], "brief": str(c)}
                for c in (sketch.get("constraints_brief") or [])[:12]
                if c
            ],
        }
    return render_structure_fields(
        query,
        draft,
        pseudo_ir or None,
        query_char_limit=query_char_limit,
    )


def join_structure_fields(fields: dict) -> str:
    """Single sparse-friendly string for BM25 / CE document side."""
    return "\n".join(
        [
            f"Query: {fields.get('query', '')}",
            f"Bindings: {fields.get('bindings', '')}",
            f"Constraints: {fields.get('constraints', '')}",
        ]
    )


def parse_structure_doc(raw: Any) -> Optional[dict]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, dict):
        obj = raw
    else:
        text = str(raw).strip()
        if not text.startswith("{"):
            return None
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    out = {k: str(obj.get(k, "")) for k in STRUCTURE_FIELD_NAMES}
    return out


def structure_doc_from_row(row: dict, *, query_char_limit: int = 300) -> dict:
    """Precomputed structure_doc for Train corpus indexing."""
    pre = parse_structure_doc(row.get("structure_doc"))
    if pre and pre.get("query"):
        return pre
    from .pipeline import parse_label_model  # noqa: WPS433

    lm = parse_label_model(str(row.get("Label-model", "")))
    data_plan = (lm or {}).get("data_plan") or {}
    model_ir = (lm or {}).get("model_ir")
    if model_ir is None:
        model_ir = (lm or {}).get("model_spec")
    if model_ir is None:
        from .ir_codegen import normalize_model_ir  # noqa: WPS433

        ptype = str(row.get("Problem Type") or data_plan.get("problem_type") or "Others")
        model_ir = normalize_model_ir(None, ptype)
    return render_structure_fields(
        str(row.get("Query", "")),
        data_plan,
        model_ir,
        query_char_limit=query_char_limit,
    )
