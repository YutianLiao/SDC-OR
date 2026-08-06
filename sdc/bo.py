"""Gaussian Process Bayesian optimization with RBF kernel + EI."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def rbf_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    *,
    lengthscale: float = 0.35,
    variance: float = 1.0,
) -> np.ndarray:
    """Squared-exponential (RBF) kernel: k = σ² exp(-0.5 ||x-x'||² / ℓ²)."""
    X1 = np.atleast_2d(X1).astype(float)
    X2 = np.atleast_2d(X2).astype(float)
    # ||a-b||² = ||a||² + ||b||² - 2 a·b
    a2 = np.sum(X1 ** 2, axis=1, keepdims=True)
    b2 = np.sum(X2 ** 2, axis=1, keepdims=True).T
    sq = np.maximum(a2 + b2 - 2.0 * (X1 @ X2.T), 0.0)
    ls = max(float(lengthscale), 1e-6)
    return variance * np.exp(-0.5 * sq / (ls * ls))


def gp_posterior(
    X: np.ndarray,
    y: np.ndarray,
    X_star: np.ndarray,
    *,
    lengthscale: float = 0.35,
    variance: float = 1.0,
    noise: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return predictive mean and std for a zero-mean GP with RBF kernel."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).reshape(-1)
    X_star = np.atleast_2d(np.asarray(X_star, dtype=float))
    if len(y) == 0:
        kss = np.sqrt(np.maximum(np.diag(rbf_kernel(X_star, X_star, lengthscale=lengthscale, variance=variance)), 0.0))
        return np.zeros(len(X_star)), kss

    K = rbf_kernel(X, X, lengthscale=lengthscale, variance=variance)
    K = K + (noise + 1e-8) * np.eye(len(y))
    K_s = rbf_kernel(X, X_star, lengthscale=lengthscale, variance=variance)
    K_ss = rbf_kernel(X_star, X_star, lengthscale=lengthscale, variance=variance)

    try:
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        v = np.linalg.solve(L, K_s)
        mu = K_s.T @ alpha
        var = np.maximum(np.diag(K_ss) - np.sum(v ** 2, axis=0), 0.0)
    except np.linalg.LinAlgError:
        # Fallback: ridge via pinv
        K_inv = np.linalg.pinv(K)
        mu = K_s.T @ (K_inv @ y)
        var = np.maximum(np.diag(K_ss) - np.sum(K_s * (K_inv @ K_s), axis=0), 0.0)
    return mu, np.sqrt(var)


def expected_improvement(
    mu: np.ndarray,
    sigma: np.ndarray,
    best: float,
    *,
    xi: float = 0.01,
) -> np.ndarray:
    """EI for maximization: E[max(0, f - best - xi)]."""
    mu = np.asarray(mu, dtype=float).reshape(-1)
    sigma = np.asarray(sigma, dtype=float).reshape(-1)
    ei = np.zeros_like(mu)
    mask = sigma > 1e-12
    if not np.any(mask):
        return ei
    z = (mu[mask] - best - xi) / sigma[mask]
    ei[mask] = (mu[mask] - best - xi) * np.array([_norm_cdf(float(zi)) for zi in z]) + sigma[mask] * np.array(
        [_norm_pdf(float(zi)) for zi in z]
    )
    return ei


@dataclass(frozen=True)
class SearchDim:
    name: str
    kind: str  # continuous | integer | categorical | bool
    low: float = 0.0
    high: float = 1.0
    choices: Tuple[Any, ...] = ()


RAG_SEARCH_SPACE: Tuple[SearchDim, ...] = (
    SearchDim("top_k", "integer", 1, 5),
    SearchDim("recall_k", "categorical", choices=(10, 15, 20, 30)),
    SearchDim("rrf_k", "categorical", choices=(30, 60, 90)),
    SearchDim("bm25_k1", "continuous", 0.8, 2.0),
    SearchDim("bm25_b", "continuous", 0.0, 1.0),
    SearchDim("planner_retries", "integer", 1, 3),
    SearchDim(
        "mode",
        "categorical",
        choices=(
            "agentic_multifield_rerank",
            "agentic_hybrid_rerank",
            "agentic_hybrid",
            "agentic_bm25",
        ),
    ),
    SearchDim("query_char_limit", "categorical", choices=(150, 300, 450)),
    SearchDim("rerank_enabled", "bool"),
)


def _unit_to_value(u: float, dim: SearchDim) -> Any:
    u = float(np.clip(u, 0.0, 1.0))
    if dim.kind == "continuous":
        return round(dim.low + u * (dim.high - dim.low), 4)
    if dim.kind == "integer":
        # inclusive integer range
        n = int(dim.high) - int(dim.low) + 1
        idx = min(n - 1, int(u * n))
        return int(dim.low) + idx
    if dim.kind == "bool":
        return u >= 0.5
    # categorical
    choices = dim.choices
    idx = min(len(choices) - 1, int(u * len(choices)))
    return choices[idx]


def _value_to_unit(val: Any, dim: SearchDim) -> float:
    if dim.kind == "continuous":
        if dim.high <= dim.low:
            return 0.0
        return float(np.clip((float(val) - dim.low) / (dim.high - dim.low), 0.0, 1.0))
    if dim.kind == "integer":
        n = int(dim.high) - int(dim.low)
        if n <= 0:
            return 0.0
        return float(np.clip((int(val) - int(dim.low)) / n, 0.0, 1.0))
    if dim.kind == "bool":
        return 1.0 if bool(val) else 0.0
    choices = list(dim.choices)
    try:
        idx = choices.index(val)
    except ValueError:
        idx = 0
    if len(choices) <= 1:
        return 0.0
    return idx / (len(choices) - 1)


def encode_rag_params(params: dict, space: Sequence[SearchDim] = RAG_SEARCH_SPACE) -> np.ndarray:
    flat = {
        "top_k": params.get("top_k", 2),
        "recall_k": params.get("recall_k", 20),
        "rrf_k": params.get("rrf_k", 60),
        "bm25_k1": params.get("bm25_k1", 1.2),
        "bm25_b": params.get("bm25_b", 0.75),
        "planner_retries": params.get("planner_retries", 2),
        "mode": params.get("mode", "legacy_bm25"),
        "query_char_limit": (params.get("draft") or {}).get("query_char_limit", 300),
        "rerank_enabled": (params.get("rerank") or {}).get("enabled", True),
    }
    return np.array([_value_to_unit(flat[d.name], d) for d in space], dtype=float)


def decode_rag_params(x: np.ndarray, space: Sequence[SearchDim] = RAG_SEARCH_SPACE) -> dict:
    vals = {_d.name: _unit_to_value(float(u), _d) for _d, u in zip(space, np.asarray(x).reshape(-1))}
    return {
        "top_k": int(vals["top_k"]),
        "recall_k": int(vals["recall_k"]),
        "rrf_k": int(vals["rrf_k"]),
        "bm25_k1": float(vals["bm25_k1"]),
        "bm25_b": float(vals["bm25_b"]),
        "planner_retries": int(vals["planner_retries"]),
        "mode": str(vals["mode"]),
        "draft": {"query_char_limit": int(vals["query_char_limit"])},
        "rerank": {"enabled": bool(vals["rerank_enabled"])},
    }


def random_rag_params(
    rng: random.Random,
    *,
    base_mode: str = "legacy_bm25",
    space: Sequence[SearchDim] = RAG_SEARCH_SPACE,
) -> dict:
    x = np.array([rng.random() for _ in space], dtype=float)
    params = decode_rag_params(x, space)
    # Bias toward configured base mode early on
    if rng.random() < 0.6:
        params["mode"] = base_mode
    return params


def gp_ei_suggest(
    trials: List[dict],
    rng: random.Random,
    *,
    n_candidates: int = 64,
    n_random_warmup: int = 4,
    base_mode: str = "legacy_bm25",
    lengthscale: float = 0.35,
    variance: float = 1.0,
    noise: float = 1e-4,
    xi: float = 0.01,
    space: Sequence[SearchDim] = RAG_SEARCH_SPACE,
) -> dict:
    """Suggest next RAG hyperparams via GP-RBF + Expected Improvement.

    Cold-start: uniform random until ``n_random_warmup`` observed trials.
    """
    if len(trials) < n_random_warmup:
        return random_rag_params(rng, base_mode=base_mode, space=space)

    X = np.vstack([encode_rag_params(t, space) for t in trials])
    y = np.array([float(t.get("fitness") or 0.0) for t in trials], dtype=float)
    best = float(np.max(y))

    # Candidate pool in unit cube
    cand = np.array([[rng.random() for _ in space] for _ in range(n_candidates)], dtype=float)
    # Include small jitter around the current best for local exploitation
    best_i = int(np.argmax(y))
    for _ in range(max(4, n_candidates // 8)):
        jitter = X[best_i] + rng.gauss(0, 0.08) * np.ones(len(space))
        cand = np.vstack([cand, np.clip(jitter, 0.0, 1.0)])

    mu, sigma = gp_posterior(X, y, cand, lengthscale=lengthscale, variance=variance, noise=noise)
    ei = expected_improvement(mu, sigma, best, xi=xi)
    # Tie-break with predictive mean
    order = np.lexsort((-mu, -ei))
    return decode_rag_params(cand[int(order[0])], space)
