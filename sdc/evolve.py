"""Val-only GEPA-style prompt evolution and GP-EI hyperparameter search."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .bo import gp_ei_suggest
from .pipeline import (
    LLMRunner,
    normalize_problem_type,
    run_sdc_pipeline,
)
from .retrieval import build_hybrid_retriever
from .scoring import score_generated_code


@dataclass
class PromptIndividual:
    version: str
    prompts: Dict[str, str]
    rag_params: Dict[str, Any]
    fitness: Optional[float] = None
    per_instance_scores: List[float] = field(default_factory=list)
    cost_usd: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _hash_prompts(prompts: dict) -> str:
    blob = json.dumps(prompts, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def mutate_prompt(text: str, module: str, rng: random.Random) -> str:
    """Lightweight instruction mutation (GEPA-style reflect+mutate stub)."""
    hints = {
        "classifier": [
            "\nBe strict: output exactly one type label from the allowed list.",
            "\nWhen uncertain between NRM and Others, prefer the more specific standard type.",
        ],
        "data_planner": [
            "\nAlways include row_filter when the query mentions a product subset or category.",
            "\nDouble-check column names against schema before answering.",
        ],
        "data_planner_draft": [
            "\nKeep the draft compact; focus on bindings and constraint roles for retrieval.",
            "\nInclude model_sketch.constraints_brief as short role keywords.",
        ],
        "data_planner_refine": [
            "\nPrefer Query+Schema over the draft when they conflict.",
            "\nEnsure every binding column exists in the provided schema.",
        ],
        "modeler": [
            "\nKeep constraints minimal but complete for the problem type.",
            "\nUse INTEGER variables for NRM allocation unless query says otherwise.",
        ],
    }
    pool = hints.get(module, ["\nBe precise and output valid JSON only."])
    addition = rng.choice(pool)
    if addition.strip() in text:
        return text + rng.choice(pool)
    return text + addition


def coverage_pareto_select(
    population: List[PromptIndividual],
    rng: random.Random,
) -> PromptIndividual:
    """Pick parent from non-dominated set by coverage (per-instance niche)."""
    if not population:
        raise ValueError("empty population")
    if len(population) == 1:
        return population[0]

    def dominates(a: PromptIndividual, b: PromptIndividual) -> bool:
        if not a.per_instance_scores or not b.per_instance_scores:
            return (a.fitness or 0) >= (b.fitness or 0)
        n = min(len(a.per_instance_scores), len(b.per_instance_scores))
        ge = all(a.per_instance_scores[i] >= b.per_instance_scores[i] for i in range(n))
        gt = any(a.per_instance_scores[i] > b.per_instance_scores[i] for i in range(n))
        return ge and gt

    frontier: List[PromptIndividual] = []
    for p in population:
        if not any(dominates(q, p) for q in population if q is not p):
            frontier.append(p)
    return rng.choice(frontier or population)


def _merge_rag_params(base_rag: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base_rag)
    for k, v in overrides.items():
        if k == "draft" and isinstance(v, dict):
            merged.setdefault("draft", {}).update(v)
        elif k == "rerank" and isinstance(v, dict):
            merged.setdefault("rerank", {}).update(v)
        else:
            merged[k] = v
    return merged


def evaluate_individual(
    ind: PromptIndividual,
    val_rows: List[dict],
    runner: LLMRunner,
    train_corpus_rows: List[dict],
    weights: dict,
    include_classification: bool = True,
    minibatch: Optional[List[int]] = None,
    base_rag: Optional[dict] = None,
    *,
    solver_tol: float = 1.0e-4,
    solver_time_limit: float = 120.0,
    score_with_gurobi: bool = True,
) -> PromptIndividual:
    """Score candidate on Val (or minibatch), including real Gurobi ObjVal match."""
    rag_cfg = _merge_rag_params(base_rag or {}, ind.rag_params)
    retriever = build_hybrid_retriever(train_corpus_rows, rag_cfg)

    rows = val_rows
    if minibatch is not None:
        rows = [val_rows[i] for i in minibatch if i < len(val_rows)]

    obj_hits = cls_hits = plan_ok = 0.0
    n_obj = 0
    draft_ok_n = refine_improved = 0
    total_cost = 0.0
    per_inst: List[float] = []
    n = len(rows) or 1
    solve_errors = 0

    for row in rows:
        res = run_sdc_pipeline(
            row,
            runner,
            oracle_type=False,
            use_classification=include_classification,
            use_rag=True,
            rag_index=retriever.bm25,
            retriever=retriever,
            rag_k=int(rag_cfg.get("top_k", 2)),
            max_planner_retries=int(rag_cfg.get("planner_retries", 2)),
            prompts=ind.prompts,
            rag_mode=str(rag_cfg.get("mode", "legacy_bm25")),
            query_char_limit=int((rag_cfg.get("draft") or {}).get("query_char_limit", 300)),
        )
        inst_cost = sum(c.cost_usd or 0 for c in res.calls)
        total_cost += inst_cost

        cls_score = 1.0 if (
            normalize_problem_type(res.predicted_type or "")
            == normalize_problem_type(row.get("Problem Type", ""))
        ) else 0.0
        plan_score = 1.0 if res.verifier_ok and not res.plan_invalid else 0.0

        obj_score = 0.0
        if score_with_gurobi and res.code:
            scored = score_generated_code(
                res.code,
                row.get("Label-objective"),
                str(row.get("Dataset_address") or ""),
                tol=solver_tol,
                time_limit=solver_time_limit,
            )
            if scored.get("gold") is not None:
                n_obj += 1
                obj_score = float(scored.get("correct") or 0)
            if scored.get("error"):
                solve_errors += 1
        elif res.status == "ok":
            # Offline / no-solver path: do not pretend objective accuracy.
            obj_score = 0.0

        per_inst.append(0.7 * obj_score + 0.15 * cls_score + 0.10 * plan_score)
        obj_hits += obj_score
        cls_hits += cls_score
        plan_ok += plan_score
        if res.extra.get("draft_ok"):
            draft_ok_n += 1
        if res.extra.get("draft_to_final_changed") and res.verifier_ok:
            refine_improved += 1

    max_cost = max(total_cost, 1e-6)
    cost_term = 1.0 - min(total_cost / (0.5 * max_cost + total_cost), 1.0)
    obj_acc = (obj_hits / n_obj) if n_obj else 0.0
    fitness = (
        weights.get("objective_accuracy", 0.70) * obj_acc
        + weights.get("classification_accuracy", 0.15) * (cls_hits / n)
        + weights.get("plan_valid_rate", 0.10) * (plan_ok / n)
        + weights.get("cost_saving", 0.05) * cost_term
    )
    ind.fitness = fitness
    ind.per_instance_scores = per_inst
    ind.cost_usd = total_cost
    ind.metadata = {
        "draft_ok_rate": draft_ok_n / n,
        "draft_to_refine_change_rate": refine_improved / n,
        "rag_mode": rag_cfg.get("mode"),
        "objective_accuracy": obj_acc,
        "n_scored_objectives": n_obj,
        "gurobi_solve_errors": solve_errors,
        "score_with_gurobi": score_with_gurobi,
    }
    return ind


def bayesian_sample(
    trials: List[dict],
    rng: random.Random,
    n_candidates: int = 64,
    base_mode: str = "legacy_bm25",
) -> dict:
    """GP-RBF + Expected Improvement suggestion over RAG hyperparameters."""
    return gp_ei_suggest(
        trials,
        rng,
        n_candidates=n_candidates,
        base_mode=base_mode,
    )

def run_evolution(
    cfg: dict,
    train_rows: List[dict],
    val_rows: List[dict],
    runner: LLMRunner,
    out_dir: Path,
    seed: int = 20250101,
) -> dict:
    """GEPA-style evolution + GP-EI Bayesian optimization on Val only."""
    rng = random.Random(seed)
    evo = cfg.get("evolution", {})
    weights = evo.get("fitness_weights", {})
    max_children = int(evo.get("max_children", 12))
    max_trials = int(evo.get("max_bo_trials", 30))
    minibatch_size = int(evo.get("val_minibatch_size", 8))
    modules = evo.get(
        "modules",
        ["classifier", "data_planner", "data_planner_draft", "data_planner_refine", "modeler"],
    )
    common = cfg.get("common", {})
    solver_tol = float(common.get("solver_tolerance", 1.0e-4))
    solver_time_limit = float(
        evo.get("solver_time_limit_s", min(120.0, float(common.get("solver_time_limit_s", 300.0))))
    )
    # A dry-run must never invoke Gurobi or claim objective accuracy, even if
    # production config enables it.
    score_with_gurobi = (
        not bool(getattr(runner, "dry_run", False))
        and bool(evo.get("score_with_gurobi", True))
    )

    base_prompts = copy.deepcopy(cfg.get("prompts", {}))
    base_rag = copy.deepcopy(cfg.get("rag", {}))
    base_rag.setdefault("top_k", 2)
    base_rag.setdefault("bm25_k1", 1.2)
    base_rag.setdefault("bm25_b", 0.75)
    base_rag.setdefault("planner_retries", common.get("max_retries", 2))
    base_rag.setdefault("recall_k", 20)
    base_rag.setdefault("rrf_k", 60)
    base_rag.setdefault("mode", "legacy_bm25")

    eval_kwargs = dict(
        base_rag=base_rag,
        solver_tol=solver_tol,
        solver_time_limit=solver_time_limit,
        score_with_gurobi=score_with_gurobi,
    )

    population: List[PromptIndividual] = []
    baseline = PromptIndividual(
        version="v0_baseline",
        prompts=base_prompts,
        rag_params={
            "top_k": base_rag.get("top_k", 2),
            "bm25_k1": base_rag.get("bm25_k1", 1.2),
            "bm25_b": base_rag.get("bm25_b", 0.75),
            "planner_retries": base_rag.get("planner_retries", 2),
            "recall_k": base_rag.get("recall_k", 20),
            "rrf_k": base_rag.get("rrf_k", 60),
            "mode": base_rag.get("mode", "legacy_bm25"),
            "draft": {"query_char_limit": (base_rag.get("draft") or {}).get("query_char_limit", 300)},
            "rerank": {"enabled": (base_rag.get("rerank") or {}).get("enabled", True)},
        },
    )
    baseline = evaluate_individual(
        baseline, val_rows, runner, train_rows, weights,
        minibatch=list(range(min(minibatch_size, len(val_rows)))),
        **eval_kwargs,
    )
    population.append(baseline)

    children_log: List[dict] = []
    bo_trials: List[dict] = []
    module_rr = 0
    total_evo_cost = baseline.cost_usd

    for child_i in range(max_children):
        parent = coverage_pareto_select(population, rng)
        mod = modules[module_rr % len(modules)]
        module_rr += 1
        child_prompts = copy.deepcopy(parent.prompts)
        child_prompts[mod] = mutate_prompt(child_prompts.get(mod, ""), mod, rng)
        # GEPA children mutate one prompt module at a time. RAG parameter
        # search starts only after prompt selection, in the GP-EI phase below.
        rag_params = copy.deepcopy(parent.rag_params)

        child = PromptIndividual(
            version=f"v{child_i + 1}_{mod}",
            prompts=child_prompts,
            rag_params=rag_params,
        )
        mb = list(range(min(minibatch_size, len(val_rows))))
        child = evaluate_individual(
            child, val_rows, runner, train_rows, weights, minibatch=mb, **eval_kwargs,
        )
        total_evo_cost += child.cost_usd
        population.append(child)
        children_log.append({
            "version": child.version,
            "mutated_module": mod,
            "fitness_minibatch": child.fitness,
            "cost_usd": child.cost_usd,
            "prompt_hash": _hash_prompts(child.prompts),
            "rag_params": child.rag_params,
            "metadata": child.metadata,
        })

    # Full Val re-eval for top candidates
    ranked = sorted(population, key=lambda p: p.fitness or 0, reverse=True)[:3]
    full_results = []
    for cand in ranked:
        full = evaluate_individual(
            copy.deepcopy(cand), val_rows, runner, train_rows, weights, **eval_kwargs,
        )
        full_results.append({
            "version": full.version,
            "fitness": full.fitness,
            "cost_usd": full.cost_usd,
            "rag_params": full.rag_params,
            "prompts": full.prompts,
            "metadata": full.metadata,
        })

    winner = ranked[0]
    for fr, cand in zip(full_results, ranked):
        if fr.get("fitness", 0) >= (winner.fitness or 0):
            winner = cand
            winner.fitness = fr.get("fitness", winner.fitness)
            winner.metadata = fr.get("metadata", winner.metadata)

    # GP-EI trials on winner neighborhood (fixed prompts, vary RAG params)
    for trial_i in range(max_trials):
        params = bayesian_sample(
            bo_trials, rng, base_mode=str(base_rag.get("mode", "legacy_bm25"))
        )
        trial_ind = PromptIndividual(
            version=f"bo_{trial_i}",
            prompts=copy.deepcopy(winner.prompts),
            rag_params=params,
        )
        trial_ind = evaluate_individual(
            trial_ind, val_rows, runner, train_rows, weights,
            minibatch=list(range(min(minibatch_size, len(val_rows)))),
            **eval_kwargs,
        )
        total_evo_cost += trial_ind.cost_usd
        record = {"trial": trial_i, "fitness": trial_ind.fitness, **params}
        bo_trials.append(record)
        if trial_ind.fitness and trial_ind.fitness > (winner.fitness or 0):
            winner = trial_ind

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "baseline_fitness": baseline.fitness,
        "best": {
            "version": winner.version,
            "fitness": winner.fitness,
            "prompts": winner.prompts,
            "rag_params": winner.rag_params,
            "prompt_hash": _hash_prompts(winner.prompts),
            "metadata": winner.metadata,
        },
        "children": children_log,
        "full_val_reruns": full_results,
        "bo_trials": bo_trials,
        "bo_method": "gp_rbf_ei",
        "score_with_gurobi": score_with_gurobi,
        "total_evolution_cost_usd": total_evo_cost,
        "population_size": len(population),
    }
    (out_dir / "evolution_state.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "best_prompts.json").write_text(
        json.dumps({
            "prompts": winner.prompts,
            "rag_params": winner.rag_params,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return artifact


def load_evolved(cfg: dict, evolution_dir: Path) -> Tuple[dict, dict]:
    path = evolution_dir / "best_prompts.json"
    if not path.is_file():
        return cfg.get("prompts", {}), cfg.get("rag", {})
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("prompts", {}), data.get("rag_params", {})
