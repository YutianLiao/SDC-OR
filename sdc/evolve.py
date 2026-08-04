"""Val-only GEPA-style prompt evolution and TPE hyperparameter search."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .pipeline import (
    BM25Index,
    LLMRunner,
    build_corpus_from_rows,
    compute_rag_metrics,
    extract_schema,
    normalize_problem_type,
    plan_example_from_row,
    run_sdc_pipeline,
    run_bare,
    verify_data_plan,
)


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


def evaluate_individual(
    ind: PromptIndividual,
    val_rows: List[dict],
    runner: LLMRunner,
    train_corpus_rows: List[dict],
    weights: dict,
    include_classification: bool = True,
    minibatch: Optional[List[int]] = None,
) -> PromptIndividual:
    """Score candidate on Val (or minibatch)."""
    idx = BM25Index(
        k1=float(ind.rag_params.get("bm25_k1", 1.2)),
        b=float(ind.rag_params.get("bm25_b", 0.75)),
    )
    for row in train_corpus_rows:
        text = " ".join([
            str(row.get("Query", "")),
            str(row.get("Problem Type", "")),
            str(row.get("Dataset_address", ""))[:200],
        ])
        idx.add(text, {
            "instance_id": row.get("instance_id"),
            "problem_type": row.get("Problem Type"),
            "query": row.get("Query"),
            "data_plan_example": plan_example_from_row(row),
        })
    idx.build()

    rows = val_rows
    if minibatch is not None:
        rows = [val_rows[i] for i in minibatch if i < len(val_rows)]

    obj_hits = cls_hits = plan_ok = 0
    total_cost = 0.0
    per_inst: List[float] = []
    n = len(rows) or 1

    for row in rows:
        res = run_sdc_pipeline(
            row,
            runner,
            oracle_type=False,
            use_classification=include_classification,
            use_rag=True,
            rag_index=idx,
            rag_k=int(ind.rag_params.get("top_k", 2)),
            max_planner_retries=int(ind.rag_params.get("planner_retries", 2)),
            prompts=ind.prompts,
        )
        inst_cost = sum(c.cost_usd or 0 for c in res.calls)
        total_cost += inst_cost

        obj_score = 0.0  # filled after scoring in full pipeline; proxy here
        cls_score = 1.0 if (
            normalize_problem_type(res.predicted_type or "")
            == normalize_problem_type(row.get("Problem Type", ""))
        ) else 0.0
        plan_score = 1.0 if res.verifier_ok and not res.plan_invalid else 0.0
        if res.status == "ok":
            obj_score = 0.5  # placeholder until Gurobi score
        per_inst.append(0.7 * obj_score + 0.15 * cls_score + 0.10 * plan_score)

        obj_hits += obj_score
        cls_hits += cls_score
        plan_ok += plan_score

    max_cost = max(total_cost, 1e-6)
    cost_term = 1.0 - min(total_cost / (0.5 * max_cost + total_cost), 1.0)
    fitness = (
        weights.get("objective_accuracy", 0.70) * (obj_hits / n)
        + weights.get("classification_accuracy", 0.15) * (cls_hits / n)
        + weights.get("plan_valid_rate", 0.10) * (plan_ok / n)
        + weights.get("cost_saving", 0.05) * cost_term
    )
    ind.fitness = fitness
    ind.per_instance_scores = per_inst
    ind.cost_usd = total_cost
    return ind


def tpe_sample(
    trials: List[dict],
    rng: random.Random,
    n_candidates: int = 8,
) -> dict:
    """Simple TPE-like sampler without optuna dependency."""
    if len(trials) < 4:
        return {
            "top_k": rng.randint(1, 5),
            "bm25_k1": round(rng.uniform(0.8, 2.0), 2),
            "bm25_b": round(rng.uniform(0.0, 1.0), 2),
            "planner_retries": rng.randint(1, 3),
        }
    ranked = sorted(trials, key=lambda t: t.get("fitness", 0), reverse=True)
    top = ranked[: max(1, len(ranked) // 4)]
    ref = rng.choice(top)
    return {
        "top_k": max(1, min(5, ref.get("top_k", 2) + rng.choice([-1, 0, 1]))),
        "bm25_k1": round(max(0.8, min(2.0, ref.get("bm25_k1", 1.2) + rng.uniform(-0.2, 0.2))), 2),
        "bm25_b": round(max(0.0, min(1.0, ref.get("bm25_b", 0.75) + rng.uniform(-0.1, 0.1))), 2),
        "planner_retries": max(1, min(3, ref.get("planner_retries", 2) + rng.choice([-1, 0, 1]))),
    }


def run_evolution(
    cfg: dict,
    train_rows: List[dict],
    val_rows: List[dict],
    runner: LLMRunner,
    out_dir: Path,
    seed: int = 20250101,
) -> dict:
    """GEPA-style evolution + TPE on Val only."""
    rng = random.Random(seed)
    evo = cfg.get("evolution", {})
    weights = evo.get("fitness_weights", {})
    max_children = int(evo.get("max_children", 12))
    max_trials = int(evo.get("max_optuna_trials", 30))
    minibatch_size = int(evo.get("val_minibatch_size", 8))
    modules = evo.get("modules", ["classifier", "data_planner", "modeler"])

    base_prompts = copy.deepcopy(cfg.get("prompts", {}))
    base_rag = {
        "top_k": cfg.get("rag", {}).get("top_k", 2),
        "bm25_k1": cfg.get("rag", {}).get("bm25_k1", 1.2),
        "bm25_b": cfg.get("rag", {}).get("bm25_b", 0.75),
        "planner_retries": cfg.get("common", {}).get("max_retries", 2),
    }

    population: List[PromptIndividual] = []
    baseline = PromptIndividual(
        version="v0_baseline",
        prompts=base_prompts,
        rag_params=base_rag,
    )
    baseline = evaluate_individual(
        baseline, val_rows, runner, train_rows, weights,
        minibatch=list(range(min(minibatch_size, len(val_rows)))),
    )
    population.append(baseline)

    children_log: List[dict] = []
    tpe_trials: List[dict] = []
    module_rr = 0
    total_evo_cost = baseline.cost_usd

    for child_i in range(max_children):
        parent = coverage_pareto_select(population, rng)
        mod = modules[module_rr % len(modules)]
        module_rr += 1
        child_prompts = copy.deepcopy(parent.prompts)
        child_prompts[mod] = mutate_prompt(child_prompts.get(mod, ""), mod, rng)
        rag_params = tpe_sample(tpe_trials, rng) if tpe_trials else copy.deepcopy(parent.rag_params)

        child = PromptIndividual(
            version=f"v{child_i + 1}_{mod}",
            prompts=child_prompts,
            rag_params=rag_params,
        )
        mb = list(range(min(minibatch_size, len(val_rows))))
        child = evaluate_individual(
            child, val_rows, runner, train_rows, weights, minibatch=mb,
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
        })

    # Full Val re-eval for top candidates
    ranked = sorted(population, key=lambda p: p.fitness or 0, reverse=True)[:3]
    full_results = []
    for cand in ranked:
        full = evaluate_individual(
            copy.deepcopy(cand), val_rows, runner, train_rows, weights,
        )
        full_results.append(asdict(full) if hasattr(full, "__dict__") else {
            "version": full.version,
            "fitness": full.fitness,
            "cost_usd": full.cost_usd,
            "rag_params": full.rag_params,
            "prompts": full.prompts,
        })

    best = max(full_results, key=lambda x: x.get("fitness", 0))
    winner = ranked[0]
    for fr, cand in zip(full_results, ranked):
        if fr.get("fitness", 0) >= (winner.fitness or 0):
            winner = cand

    # TPE trials on winner neighborhood
    for trial_i in range(max_trials):
        params = tpe_sample(tpe_trials, rng)
        trial_ind = PromptIndividual(
            version=f"tpe_{trial_i}",
            prompts=copy.deepcopy(winner.prompts),
            rag_params=params,
        )
        trial_ind = evaluate_individual(
            trial_ind, val_rows, runner, train_rows, weights,
            minibatch=list(range(min(minibatch_size, len(val_rows)))),
        )
        total_evo_cost += trial_ind.cost_usd
        record = {"trial": trial_i, "fitness": trial_ind.fitness, **params}
        tpe_trials.append(record)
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
        },
        "children": children_log,
        "full_val_reruns": full_results,
        "tpe_trials": tpe_trials,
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