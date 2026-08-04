"""Val-set prompt evolution and RAG hyperparameter search."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .bo import gp_ei_suggest
from .metrics import compute_val_type_metrics
from .parallel import map_parallel, resolve_workers
from .pipeline import (
    LLMRunner,
    normalize_problem_type,
    run_sdc_pipeline,
)
from .retrieval import build_hybrid_retriever
from .scoring import score_generated_code

PKG_DIR = Path(__file__).resolve().parent

PRIMARY_METRICS = {
    "classifier": "cls_star",
    "data_planner": "plan_star",
    "data_planner_draft": "plan_star",
    "data_planner_refine": "plan_star",
    "modeler": "obj_star",
}

AGENTIC_ONLY_MODULES = frozenset({"data_planner_draft", "data_planner_refine"})


@dataclass
class PromptIndividual:
    version: str
    prompts: Dict[str, str]
    rag_params: Dict[str, Any]
    fitness: Optional[float] = None
    cls_star: float = 0.0
    plan_star: float = 0.0
    obj_star: float = 0.0
    ir_star: float = 0.0
    cost_usd: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_version: Optional[str] = None
    mutated_module: Optional[str] = None
    hint_id: Optional[str] = None
    hint_text: Optional[str] = None
    used_hint_ids: List[str] = field(default_factory=list)


def _hash_prompts(prompts: dict) -> str:
    blob = json.dumps(prompts, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_hint_library(path: Path | None = None) -> List[dict]:
    p = path or (PKG_DIR / "evolution_hints.yaml")
    if not p.is_file():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return list(data.get("hints") or [])


def hints_for_module(
    library: List[dict],
    module: str,
    mode: str,
    used_ids: Optional[List[str]] = None,
) -> List[dict]:
    used = set(used_ids or [])
    out = []
    for h in library:
        if h.get("module") != module:
            continue
        modes = h.get("compatible_modes") or []
        if modes and mode not in modes:
            continue
        if h.get("id") in used:
            continue
        out.append(h)
    return out


def mutate_prompt_with_hint(
    text: str,
    hint: dict,
) -> str:
    addition = str(hint.get("text") or "").strip()
    if not addition:
        return text
    if addition in text:
        return text
    return text.rstrip() + "\n" + addition


def type_geom_pareto_select(
    population: List[PromptIndividual],
    rng: random.Random,
) -> PromptIndividual:
    """Non-dominated set on (cls_star, plan_star, obj_star); random from frontier."""
    if not population:
        raise ValueError("empty population")
    if len(population) == 1:
        return population[0]

    def key(p: PromptIndividual) -> Tuple[float, float, float]:
        return (p.cls_star, p.plan_star, p.obj_star)

    def dominates(a: PromptIndividual, b: PromptIndividual) -> bool:
        ka, kb = key(a), key(b)
        ge = all(ka[i] >= kb[i] for i in range(3))
        gt = any(ka[i] > kb[i] for i in range(3))
        return ge and gt

    frontier: List[PromptIndividual] = []
    for p in population:
        if not any(dominates(q, p) for q in population if q is not p):
            frontier.append(p)
    return rng.choice(frontier or population)


coverage_pareto_select = type_geom_pareto_select


def bottleneck_sample_module(
    parent: PromptIndividual,
    modules: List[str],
    mode: str,
    rng: random.Random,
    *,
    policy: str = "bottleneck_sample",
    round_robin_idx: int = 0,
) -> Tuple[str, str]:
    """Pick module to mutate. Returns (module, notes)."""
    compatible = []
    for m in modules:
        if m in AGENTIC_ONLY_MODULES and not str(mode).startswith("agentic"):
            continue
        compatible.append(m)
    if not compatible:
        compatible = [m for m in modules if m not in AGENTIC_ONLY_MODULES] or list(modules)

    if policy == "round_robin":
        mod = compatible[round_robin_idx % len(compatible)]
        return mod, "round_robin"

    # Shortfall weights: lower star → higher weight
    scores = {
        "classifier": 1.0 - parent.cls_star,
        "data_planner": 1.0 - parent.plan_star,
        "data_planner_draft": 1.0 - parent.plan_star,
        "data_planner_refine": 1.0 - parent.plan_star,
        "modeler": 1.0 - parent.obj_star,
    }
    weights = [max(0.05, scores.get(m, 0.2)) for m in compatible]
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for m, w in zip(compatible, weights):
        acc += w
        if r <= acc:
            return m, "bottleneck_sample"
    return compatible[-1], "bottleneck_sample"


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
    weights: Optional[dict] = None,
    include_classification: bool = True,
    minibatch: Optional[List[int]] = None,  # deprecated for formal; debug only
    base_rag: Optional[dict] = None,
    *,
    solver_tol: float = 1.0e-4,
    solver_time_limit: float = 120.0,
    score_with_gurobi: bool = True,
    codegen_mode: str = "ir_recipes",
    geom_eps: float = 1e-6,
    no_type_routing: bool = False,
    workers: int = 1,
) -> PromptIndividual:
    """Score candidate on full Val (or optional debug minibatch). Fitness = Obj*."""
    rag_cfg = _merge_rag_params(base_rag or {}, ind.rag_params)
    retriever = build_hybrid_retriever(train_corpus_rows, rag_cfg)

    rows = val_rows
    if minibatch is not None:
        rows = [val_rows[i] for i in minibatch if i < len(val_rows)]

    n = len(rows) or 1

    def _eval_row(row: dict) -> Tuple[dict, float, bool, bool, bool]:
        res = run_sdc_pipeline(
            row,
            runner,
            oracle_type=False,
            use_classification=include_classification and not no_type_routing,
            use_rag=True,
            rag_index=retriever.bm25,
            retriever=retriever,
            rag_k=int(rag_cfg.get("top_k", 2)),
            max_planner_retries=int(rag_cfg.get("planner_retries", 2)),
            prompts=ind.prompts,
            rag_mode=str(rag_cfg.get("mode", "legacy_bm25")),
            query_char_limit=int((rag_cfg.get("draft") or {}).get("query_char_limit", 300)),
            no_type_routing=no_type_routing,
            codegen_mode=codegen_mode,
            filter_by_type=bool(rag_cfg.get("filter_by_type", True)),
        )
        inst_cost = sum(c.cost_usd or 0 for c in res.calls)

        cls_score = 1.0 if (
            normalize_problem_type(res.predicted_type or "")
            == normalize_problem_type(row.get("Problem Type", ""))
        ) else 0.0
        if no_type_routing:
            cls_score = 1.0  # classification not applicable
        plan_score = 1.0 if res.verifier_ok and not res.plan_invalid else 0.0
        ir_score = 1.0 if getattr(res, "ir_valid", False) else 0.0

        obj_score = 0.0
        solve_err = False
        if score_with_gurobi and res.code:
            scored = score_generated_code(
                res.code,
                row.get("Label-objective"),
                str(row.get("Dataset_address") or ""),
                tol=solver_tol,
                time_limit=solver_time_limit,
            )
            if scored.get("gold") is not None:
                obj_score = float(scored.get("correct") or 0)
            if scored.get("error"):
                solve_err = True

        metrics_row = {
            "cls": cls_score,
            "plan": plan_score,
            "obj": obj_score,
            "ir": ir_score,
        }
        draft_ok = bool(res.extra.get("draft_ok"))
        refine_ok = bool(res.extra.get("draft_to_final_changed") and res.verifier_ok)
        return metrics_row, inst_cost, draft_ok, refine_ok, solve_err

    outcomes = map_parallel(_eval_row, rows, workers=workers)
    per_row = [o[0] for o in outcomes]
    total_cost = sum(o[1] for o in outcomes)
    draft_ok_n = sum(1 for o in outcomes if o[2])
    refine_improved = sum(1 for o in outcomes if o[3])
    solve_errors = sum(1 for o in outcomes if o[4])

    metrics = compute_val_type_metrics(rows, per_row, eps=geom_eps)
    ind.cls_star = float(metrics["cls_star"])
    ind.plan_star = float(metrics["plan_star"])
    ind.obj_star = float(metrics["obj_star"])
    ind.ir_star = float(metrics["ir_star"])
    ind.fitness = float(metrics["obj_star"])  # business fitness = Obj*
    ind.cost_usd = total_cost
    ind.metadata = {
        **metrics,
        "draft_ok_rate": draft_ok_n / n,
        "draft_to_refine_change_rate": refine_improved / n,
        "rag_mode": rag_cfg.get("mode"),
        "gurobi_solve_errors": solve_errors,
        "score_with_gurobi": score_with_gurobi,
        "eval_scope": "minibatch" if minibatch is not None else "full_val",
        "codegen_mode": codegen_mode,
        "total_cost_usd": total_cost,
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


def _child_record(
    child: PromptIndividual,
    parent: PromptIndividual,
    *,
    notes: str = "",
) -> dict:
    metrics = {
        "obj_star": child.obj_star,
        "cls_star": child.cls_star,
        "plan_star": child.plan_star,
        "ir_star": child.ir_star,
        "fitness": child.fitness,
        "cost_usd": child.cost_usd,
    }
    parent_metrics = {
        "obj_star": parent.obj_star,
        "cls_star": parent.cls_star,
        "plan_star": parent.plan_star,
        "ir_star": parent.ir_star,
        "fitness": parent.fitness,
        "cost_usd": parent.cost_usd,
    }
    delta = {k: float(metrics[k] or 0) - float(parent_metrics[k] or 0) for k in metrics}
    primary = PRIMARY_METRICS.get(child.mutated_module or "", "obj_star")
    return {
        "version": child.version,
        "parent_version": parent.version,
        "mutated_module": child.mutated_module,
        "hint_id": child.hint_id,
        "hint_text": (child.hint_text or "")[:200],
        "prompts_hash": _hash_prompts(child.prompts),
        "rag_params": child.rag_params,
        "eval_scope": child.metadata.get("eval_scope", "full_val"),
        "metrics": metrics,
        "parent_metrics": parent_metrics,
        "delta": delta,
        "primary_metric": primary,
        "delta_primary": delta.get(primary, 0.0),
        "accepted_to_population": True,
        "notes": notes,
        "metadata": {
            "T_val": child.metadata.get("T_val"),
            "n_by_type": child.metadata.get("n_by_type"),
        },
    }


def _attribution_report(children: List[dict]) -> dict:
    by_mod: Dict[str, List[dict]] = {}
    for c in children:
        by_mod.setdefault(c.get("mutated_module") or "unknown", []).append(c)
    summary = {}
    for mod, items in by_mod.items():
        deltas = [float(x.get("delta_primary") or 0) for x in items]
        wins = sum(1 for d in deltas if d > 0)
        summary[mod] = {
            "n_mutates": len(items),
            "mean_delta_primary": sum(deltas) / len(deltas) if deltas else 0.0,
            "win_rate_vs_parent": wins / len(items) if items else 0.0,
        }
    return {"by_module": summary, "n_children": len(children)}


def run_evolution(
    cfg: dict,
    train_rows: List[dict],
    val_rows: List[dict],
    runner: LLMRunner,
    out_dir: Path,
    seed: int = 20250101,
    workers: Optional[int] = None,
) -> dict:
    """GEPA-style evolution + GP-EI Bayesian optimization on full Val."""
    rng = random.Random(seed)
    evo = cfg.get("evolution", {})
    max_children = int(evo.get("max_children", 12))
    max_trials = int(evo.get("max_bo_trials", 30))
    modules = evo.get(
        "modules",
        ["classifier", "data_planner", "data_planner_draft", "data_planner_refine", "modeler"],
    )
    selection_policy = str(evo.get("selection_policy", "bottleneck_sample"))
    hint_path = evo.get("hint_library")
    hint_lib = load_hint_library(
        (PKG_DIR / hint_path) if hint_path and not Path(hint_path).is_absolute()
        else (Path(hint_path) if hint_path else None)
    )
    geom_eps = float(evo.get("geom_epsilon", 1e-6))
    common = cfg.get("common", {})
    solver_tol = float(common.get("solver_tolerance", 1.0e-4))
    solver_time_limit = float(
        evo.get("solver_time_limit_s", min(120.0, float(common.get("solver_time_limit_s", 300.0))))
    )
    score_with_gurobi = (
        not bool(getattr(runner, "dry_run", False))
        and bool(evo.get("score_with_gurobi", True))
    )
    codegen_mode = str(cfg.get("codegen", {}).get("mode", "ir_recipes"))
    n_workers = resolve_workers(workers, cfg)

    base_prompts = copy.deepcopy(cfg.get("prompts", {}))
    base_rag = copy.deepcopy(cfg.get("rag", {}))
    base_rag.setdefault("top_k", 2)
    base_rag.setdefault("bm25_k1", 1.2)
    base_rag.setdefault("bm25_b", 0.75)
    base_rag.setdefault("planner_retries", common.get("max_retries", 2))
    base_rag.setdefault("recall_k", 20)
    base_rag.setdefault("rrf_k", 60)
    base_rag.setdefault("mode", "agentic_hybrid_rerank")

    # Optional debug minibatch only
    dev_mb = evo.get("dev_minibatch_size")
    minibatch = list(range(min(int(dev_mb), len(val_rows)))) if dev_mb else None

    eval_kwargs = dict(
        base_rag=base_rag,
        solver_tol=solver_tol,
        solver_time_limit=solver_time_limit,
        score_with_gurobi=score_with_gurobi,
        codegen_mode=codegen_mode,
        geom_eps=geom_eps,
        minibatch=minibatch,
        workers=n_workers,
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
            "mode": base_rag.get("mode", "agentic_hybrid_rerank"),
            "filter_by_type": base_rag.get("filter_by_type", True),
            "draft": {"query_char_limit": (base_rag.get("draft") or {}).get("query_char_limit", 300)},
            "rerank": {"enabled": (base_rag.get("rerank") or {}).get("enabled", True)},
        },
    )
    baseline = evaluate_individual(
        baseline, val_rows, runner, train_rows, **eval_kwargs,
    )
    population.append(baseline)

    children_log: List[dict] = []
    bo_trials: List[dict] = []
    module_rr = 0
    total_evo_cost = baseline.cost_usd
    mode = str(base_rag.get("mode", "agentic_hybrid_rerank"))

    for child_i in range(max_children):
        parent = type_geom_pareto_select(population, rng)
        mod, note = bottleneck_sample_module(
            parent, modules, mode, rng,
            policy=selection_policy,
            round_robin_idx=module_rr,
        )
        module_rr += 1

        candidates = hints_for_module(hint_lib, mod, mode, parent.used_hint_ids)
        if not candidates:
            # Fallback tiny hints if library empty for module
            candidates = [{
                "id": f"{mod}.fallback_v1",
                "module": mod,
                "text": "\nBe precise and output valid JSON only.",
            }]
            note = note + ";hint_fallback"
        hint = rng.choice(candidates)

        child_prompts = copy.deepcopy(parent.prompts)
        child_prompts[mod] = mutate_prompt_with_hint(
            child_prompts.get(mod, ""), hint
        )
        rag_params = copy.deepcopy(parent.rag_params)

        child = PromptIndividual(
            version=f"v{child_i + 1}_{mod}",
            prompts=child_prompts,
            rag_params=rag_params,
            parent_version=parent.version,
            mutated_module=mod,
            hint_id=hint.get("id"),
            hint_text=str(hint.get("text") or ""),
            used_hint_ids=list(parent.used_hint_ids) + [str(hint.get("id"))],
        )
        child = evaluate_individual(
            child, val_rows, runner, train_rows, **eval_kwargs,
        )
        total_evo_cost += child.cost_usd
        population.append(child)
        children_log.append(_child_record(child, parent, notes=note))

    # Winner by Obj*
    winner = max(population, key=lambda p: p.obj_star)

    # GP-EI trials on winner neighborhood (fixed prompts, vary RAG params)
    for trial_i in range(max_trials):
        params = bayesian_sample(
            bo_trials, rng, base_mode=str(base_rag.get("mode", "agentic_hybrid_rerank"))
        )
        trial_ind = PromptIndividual(
            version=f"bo_{trial_i}",
            prompts=copy.deepcopy(winner.prompts),
            rag_params=params,
        )
        trial_ind = evaluate_individual(
            trial_ind, val_rows, runner, train_rows, **eval_kwargs,
        )
        total_evo_cost += trial_ind.cost_usd
        record = {
            "trial": trial_i,
            "fitness": trial_ind.fitness,
            "obj_star": trial_ind.obj_star,
            **params,
        }
        bo_trials.append(record)
        if trial_ind.obj_star > winner.obj_star:
            winner = trial_ind

    out_dir.mkdir(parents=True, exist_ok=True)
    attr = _attribution_report(children_log)
    artifact = {
        "baseline_fitness": baseline.fitness,
        "baseline_obj_star": baseline.obj_star,
        "eval_scope": "full_val" if minibatch is None else "dev_minibatch",
        "T_val": baseline.metadata.get("T_val"),
        "n_by_type": baseline.metadata.get("n_by_type"),
        "best": {
            "version": winner.version,
            "fitness": winner.fitness,
            "obj_star": winner.obj_star,
            "cls_star": winner.cls_star,
            "plan_star": winner.plan_star,
            "ir_star": winner.ir_star,
            "prompts": winner.prompts,
            "rag_params": winner.rag_params,
            "prompt_hash": _hash_prompts(winner.prompts),
            "metadata": winner.metadata,
            "attribution_summary": attr,
        },
        "children": children_log,
        "bo_trials": bo_trials,
        "bo_method": "gp_rbf_ei",
        "score_with_gurobi": score_with_gurobi,
        "total_evolution_cost_usd": total_evo_cost,
        "population_size": len(population),
        "selection_policy": selection_policy,
        "hint_library_hash": hashlib.sha256(
            (PKG_DIR / "evolution_hints.yaml").read_bytes()
            if (PKG_DIR / "evolution_hints.yaml").is_file() else b""
        ).hexdigest()[:12],
        "config_sha256": cfg.get("_config_sha256"),
        "seed": seed,
    }
    (out_dir / "evolution_state.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "children.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in children_log) + ("\n" if children_log else ""),
        encoding="utf-8",
    )
    (out_dir / "attribution_report.json").write_text(
        json.dumps(attr, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "best_prompts.json").write_text(
        json.dumps({
            "prompts": winner.prompts,
            "rag_params": winner.rag_params,
            "fitness": winner.fitness,
            "obj_star": winner.obj_star,
            "cls_star": winner.cls_star,
            "plan_star": winner.plan_star,
            "attribution_summary": attr,
            "T_val": winner.metadata.get("T_val"),
            "n_by_type": winner.metadata.get("n_by_type"),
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
