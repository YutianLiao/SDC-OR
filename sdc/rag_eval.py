"""RAG quality survey: offline retrieval metrics + optional LLM-as-Judge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .parallel import map_parallel
from .pipeline import (
    LLMRunner,
    build_corpus_from_rows,
    build_heuristic_plan,
    build_retrieval_query,
    compute_rag_metrics,
    compute_retriever_metrics,
    extract_json_block,
    extract_schema,
    normalize_problem_type,
)
from .retrieval import build_hybrid_retriever


DEFAULT_MODES = [
    "agentic_multifield_rerank",
    "agentic_hybrid_rerank",
    "agentic_hybrid",
    "agentic_bm25",
]


def survey_retrieval(
    train_rows: List[dict],
    query_rows: List[dict],
    rag_cfg: dict,
    *,
    split: str,
    modes: Optional[Sequence[str]] = None,
    repo_root: Optional[Path] = None,
    k: Optional[int] = None,
) -> List[dict]:
    """Run multi-mode retrieval metrics on a split."""
    modes = list(modes or DEFAULT_MODES)
    k = int(k or rag_cfg.get("top_k", 2))
    rows_out: List[dict] = []

    # legacy BM25 baseline (query text)
    idx = build_corpus_from_rows(
        train_rows,
        k1=float(rag_cfg.get("bm25_k1", 1.2)),
        b=float(rag_cfg.get("bm25_b", 0.75)),
    )
    m = compute_rag_metrics(query_rows, idx, k=k)
    m.update({"split": split, "mode": "legacy_bm25_query", "filter_by_type": False})
    rows_out.append(m)

    for mode in modes:
        cfg = {**rag_cfg, "mode": mode}
        # typed
        cfg_typed = {**cfg, "filter_by_type": True}
        retriever = build_hybrid_retriever(train_rows, cfg_typed, repo_root=repo_root)
        use_draft = mode.startswith("agentic")
        m2 = compute_retriever_metrics(
            query_rows, retriever, k=k, use_draft_query=use_draft
        )
        m2.update({
            "split": split,
            "mode": mode,
            "filter_by_type": True,
            "use_draft_query": use_draft,
        })
        rows_out.append(m2)

        # full-train (no type filter) — for SDC-Oracle no-type baseline
        cfg_full = {**cfg, "filter_by_type": False}
        retriever2 = build_hybrid_retriever(train_rows, cfg_full, repo_root=repo_root)
        m3 = compute_retriever_metrics(
            query_rows, retriever2, k=k, use_draft_query=use_draft
        )
        m3.update({
            "split": split,
            "mode": mode,
            "filter_by_type": False,
            "use_draft_query": use_draft,
        })
        rows_out.append(m3)

    return rows_out


def judge_retrieval(
    runner: LLMRunner,
    train_rows: List[dict],
    query_rows: List[dict],
    rag_cfg: dict,
    *,
    split: str,
    mode: str = "agentic_hybrid_rerank",
    filter_by_type: bool = True,
    prompt: str = "",
    limit: Optional[int] = None,
    repo_root: Optional[Path] = None,
    workers: int = 1,
) -> List[dict]:
    """LLM-as-Judge over retrieved structure examples (no CSV numerics)."""
    cfg = {**rag_cfg, "mode": mode, "filter_by_type": filter_by_type}
    retriever = build_hybrid_retriever(train_rows, cfg, repo_root=repo_root)
    k = int(cfg.get("top_k", 2))
    sys_prompt = prompt or runner.prompts.get("rag_judge") or (
        "You judge whether retrieved OR structure examples would help planning. "
        "Output STRICT JSON: type_match (1-5), binding_overlap (1-5), "
        "constraint_role_match (1-5), would_help_plan (bool), rationale (short)."
    )
    rows = query_rows[:limit] if limit else query_rows

    def _judge_one(row: dict) -> dict:
        gold = normalize_problem_type(str(row.get("Problem Type", "")))
        iid = row.get("instance_id")
        q = str(row.get("Query", ""))
        use_draft = mode.startswith("agentic")
        if use_draft:
            try:
                schema = extract_schema(str(row.get("Dataset_address", "")))
                draft = build_heuristic_plan(schema, gold)
            except Exception:  # noqa: BLE001
                draft = {"problem_type": gold, "tables": [], "bindings": {}}
            q_ret = build_retrieval_query(q, draft)
        else:
            q_ret = q
        ret = retriever.retrieve(
            q_ret,
            type_filter=gold if filter_by_type else None,
            exclude_id=iid,
            top_k=k,
        )
        examples = []
        for h in ret.hits:
            examples.append({
                "problem_type": h.meta.get("problem_type"),
                "data_plan_example": h.meta.get("data_plan_example"),
            })
        user = (
            f"Gold type: {gold}\nQuery (truncated):\n{q[:400]}\n\n"
            f"Retrieved examples (structure only):\n{json.dumps(examples, ensure_ascii=False)[:3000]}"
        )
        text, rec = runner.invoke("modeler", sys_prompt, user, "rag_judge")
        try:
            judged = extract_json_block(text)
        except Exception as e:  # noqa: BLE001
            judged = {"error": str(e), "would_help_plan": False}
        return {
            "split": split,
            "mode": mode,
            "filter_by_type": filter_by_type,
            "instance_id": iid,
            "gold_type": gold,
            "judge": judged,
            "latency_s": rec.latency_s,
            "cost_usd": rec.cost_usd,
        }

    return map_parallel(_judge_one, rows, workers=workers)


def aggregate_judge(records: List[dict]) -> dict:
    if not records:
        return {"n": 0}
    type_scores = []
    help_n = 0
    for r in records:
        j = r.get("judge") or {}
        if isinstance(j.get("type_match"), (int, float)):
            type_scores.append(float(j["type_match"]))
        if j.get("would_help_plan"):
            help_n += 1
    n = len(records)
    return {
        "n": n,
        "mean_type_match": sum(type_scores) / len(type_scores) if type_scores else None,
        "help_rate": help_n / n if n else 0.0,
        "judge_pass_rate": help_n / n if n else 0.0,
    }
