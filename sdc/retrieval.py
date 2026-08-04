"""Hybrid retrieval: BM25 + local embeddings + RRF + optional cross-encoder rerank."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# NOTE: do not import pipeline at module top-level — pipeline imports this module.


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass
class RetrievalHit:
    score: float
    meta: dict
    source: str = "bm25"  # bm25 | emb | fused | rerank


@dataclass
class RetrievalResult:
    hits: List[RetrievalHit] = field(default_factory=list)
    hits_bm25: List[RetrievalHit] = field(default_factory=list)
    hits_emb: List[RetrievalHit] = field(default_factory=list)
    hits_fused: List[RetrievalHit] = field(default_factory=list)
    hits_reranked: List[RetrievalHit] = field(default_factory=list)
    mode: str = "legacy_bm25"
    degradations: List[str] = field(default_factory=list)
    latency_s: float = 0.0

    def example_plans(self) -> List[dict]:
        out = []
        for h in self.hits:
            ex = h.meta.get("data_plan_example")
            if ex:
                out.append(ex)
        return out

    def instance_ids(self) -> List[Any]:
        return [h.meta.get("instance_id") for h in self.hits]

    def to_log_dict(self, truncate_query: str = "") -> dict:
        def _brief(hits: List[RetrievalHit], n: int = 5) -> List[dict]:
            return [
                {
                    "score": round(h.score, 4),
                    "instance_id": h.meta.get("instance_id"),
                    "problem_type": h.meta.get("problem_type"),
                    "source": h.source,
                }
                for h in hits[:n]
            ]

        return {
            "retrieval_mode": self.mode,
            "retrieval_query": truncate_query[:500] if truncate_query else "",
            "hits_bm25": _brief(self.hits_bm25),
            "hits_emb": _brief(self.hits_emb),
            "hits_fused": _brief(self.hits_fused),
            "hits_reranked": _brief(self.hits_reranked),
            "refine_used_examples": self.instance_ids(),
            "retrieval_degradations": list(self.degradations),
            "retrieve_latency_s": self.latency_s,
        }


# --------------------------------------------------------------------------- #
# RRF
# --------------------------------------------------------------------------- #


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievalHit]],
    k: int = 60,
) -> List[RetrievalHit]:
    """Fuse multiple ranked lists with Reciprocal Rank Fusion."""
    scores: Dict[Any, float] = {}
    metas: Dict[Any, dict] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked, start=1):
            key = hit.meta.get("instance_id")
            if key is None:
                key = id(hit.meta)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            metas[key] = hit.meta
    fused = [
        RetrievalHit(score=scores[key], meta=metas[key], source="fused")
        for key in scores
    ]
    fused.sort(key=lambda h: -h.score)
    return fused


# --------------------------------------------------------------------------- #
# Embedding index (local sentence-transformers + FAISS, with graceful degrade)
# --------------------------------------------------------------------------- #


class EmbeddingIndex:
    """Dense retrieval over Train corpus texts."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Optional[Path] = None,
        encode_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._encode_fn = encode_fn
        self.texts: List[str] = []
        self.meta: List[dict] = []
        self._vectors: Optional[np.ndarray] = None
        self._faiss = None
        self._model = None
        self.degradation: Optional[str] = None
        self.available = False

    def add(self, text: str, meta: dict) -> None:
        self.texts.append(text)
        self.meta.append(meta)

    def _corpus_hash(self) -> str:
        blob = json.dumps(
            {"model": self.model_name, "texts": self.texts},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def _cache_paths(self) -> Tuple[Path, Path]:
        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        h = self._corpus_hash()
        return (
            self.cache_dir / f"emb_{h}.npy",
            self.cache_dir / f"emb_{h}.meta.json",
        )

    def _lazy_model(self):
        if self._encode_fn is not None:
            return None
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer  # noqa: WPS433

        self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: List[str]) -> np.ndarray:
        if self._encode_fn is not None:
            vecs = self._encode_fn(texts)
            return np.asarray(vecs, dtype=np.float32)
        model = self._lazy_model()
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def build(self) -> bool:
        """Build FAISS index. Returns False on failure (caller should degrade)."""
        if not self.texts:
            self.degradation = "empty_corpus"
            self.available = False
            return False
        try:
            loaded = False
            if self.cache_dir is not None:
                vec_path, meta_path = self._cache_paths()
                if vec_path.is_file() and meta_path.is_file():
                    self._vectors = np.load(vec_path)
                    loaded = True
            if not loaded:
                self._vectors = self._encode(self.texts)
                if self.cache_dir is not None:
                    vec_path, meta_path = self._cache_paths()
                    np.save(vec_path, self._vectors)
                    meta_path.write_text(
                        json.dumps({"n": len(self.texts), "model": self.model_name}),
                        encoding="utf-8",
                    )
            # Prefer FAISS; fall back to brute-force cosine
            try:
                import faiss  # noqa: WPS433

                dim = self._vectors.shape[1]
                index = faiss.IndexFlatIP(dim)
                index.add(self._vectors)
                self._faiss = index
            except Exception:  # noqa: BLE001
                self._faiss = None
            self.available = True
            self.degradation = None
            return True
        except Exception as e:  # noqa: BLE001
            self.degradation = f"embedding_unavailable: {e}"
            self.available = False
            self._vectors = None
            self._faiss = None
            return False

    def search(
        self,
        query: str,
        top_k: int = 20,
        type_filter: Optional[str] = None,
        exclude_ids: Optional[Sequence[Any]] = None,
    ) -> List[RetrievalHit]:
        if not self.available or self._vectors is None:
            return []
        exclude = set(exclude_ids or [])
        try:
            q = self._encode([query])
        except Exception:  # noqa: BLE001
            return []

        if self._faiss is not None:
            # Over-fetch then filter
            fetch = min(max(top_k * 5, top_k), len(self.texts))
            scores, idxs = self._faiss.search(q, fetch)
            candidates = list(zip(scores[0].tolist(), idxs[0].tolist()))
        else:
            # Brute-force cosine (vectors are L2-normalized)
            sims = (self._vectors @ q[0]).tolist()
            candidates = sorted(
                enumerate(sims), key=lambda x: -x[1]
            )
            candidates = [(s, i) for i, s in candidates]

        from .pipeline import normalize_problem_type  # noqa: WPS433

        hits: List[RetrievalHit] = []
        tf = normalize_problem_type(type_filter) if type_filter else None
        for score, i in candidates:
            if i < 0 or i >= len(self.meta):
                continue
            meta = self.meta[i]
            if exclude and meta.get("instance_id") in exclude:
                continue
            if tf:
                pt = normalize_problem_type(str(meta.get("problem_type", "")))
                raw = str(meta.get("problem_type", ""))
                if pt != tf and not raw.startswith(type_filter or ""):
                    continue
            hits.append(RetrievalHit(score=float(score), meta=meta, source="emb"))
            if len(hits) >= top_k:
                break
        return hits


# --------------------------------------------------------------------------- #
# Cross-encoder reranker
# --------------------------------------------------------------------------- #


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        score_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.model_name = model_name
        self._score_fn = score_fn
        self._model = None
        self.degradation: Optional[str] = None
        self.available = score_fn is not None

    def _lazy_model(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import CrossEncoder  # noqa: WPS433

        self._model = CrossEncoder(self.model_name)
        self.available = True
        return self._model

    def rerank(
        self,
        query: str,
        hits: List[RetrievalHit],
        top_n: int,
    ) -> Tuple[List[RetrievalHit], Optional[str]]:
        if not hits:
            return [], None
        try:
            docs = []
            for h in hits:
                docs.append(
                    " ".join(
                        [
                            str(h.meta.get("problem_type", "")),
                            str(h.meta.get("query", ""))[:200],
                            json.dumps(h.meta.get("data_plan_example") or {})[:300],
                        ]
                    )
                )
            if self._score_fn is not None:
                scores = self._score_fn(query, docs)
            else:
                model = self._lazy_model()
                pairs = [[query, d] for d in docs]
                scores = model.predict(pairs).tolist()
            ranked = [
                RetrievalHit(score=float(s), meta=h.meta, source="rerank")
                for h, s in zip(hits, scores)
            ]
            ranked.sort(key=lambda x: -x.score)
            return ranked[:top_n], None
        except Exception as e:  # noqa: BLE001
            msg = f"rerank_unavailable: {e}"
            self.degradation = msg
            # Keep RRF order
            fallback = [
                RetrievalHit(score=h.score, meta=h.meta, source="fused")
                for h in hits[:top_n]
            ]
            return fallback, msg


# --------------------------------------------------------------------------- #
# Hybrid retriever
# --------------------------------------------------------------------------- #


def corpus_text_from_row(row: dict) -> str:
    return " ".join(
        [
            str(row.get("Query", "")),
            str(row.get("Problem Type", "")),
            str(row.get("Dataset_address", ""))[:200],
            str(row.get("Label-model", ""))[:500],
        ]
    )


class HybridRetriever:
    """Unified retriever supporting legacy BM25 and agentic hybrid modes."""

    VALID_MODES = (
        "legacy_bm25",
        "agentic_bm25",
        "agentic_hybrid",
        "agentic_hybrid_rerank",
    )

    def __init__(
        self,
        bm25: Any,
        embedding: Optional[EmbeddingIndex] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        mode: str = "legacy_bm25",
        top_k: int = 2,
        recall_k: int = 20,
        rrf_k: int = 60,
        filter_by_type: bool = True,
    ):
        self.bm25 = bm25
        self.embedding = embedding
        self.reranker = reranker
        self.mode = mode if mode in self.VALID_MODES else "legacy_bm25"
        self.top_k = top_k
        self.recall_k = recall_k
        self.rrf_k = rrf_k
        self.filter_by_type = filter_by_type

    def retrieve(
        self,
        query: str,
        *,
        type_filter: Optional[str] = None,
        exclude_id: Any = None,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.top_k
        tf = type_filter if self.filter_by_type else None
        exclude = [exclude_id] if exclude_id is not None else None
        result = RetrievalResult(mode=self.mode)
        recall = max(self.recall_k, k)

        # BM25 path (always available)
        bm25_raw = self.bm25.search(
            query, top_k=recall, type_filter=tf, exclude_ids=exclude
        )
        result.hits_bm25 = [
            RetrievalHit(score=s, meta=m, source="bm25") for s, m in bm25_raw
        ]

        use_emb = self.mode in ("agentic_hybrid", "agentic_hybrid_rerank")
        use_rerank = self.mode == "agentic_hybrid_rerank"

        if use_emb and self.embedding is not None:
            if not self.embedding.available and self.embedding.degradation is None:
                self.embedding.build()
            if self.embedding.available:
                result.hits_emb = self.embedding.search(
                    query, top_k=recall, type_filter=tf, exclude_ids=exclude
                )
            else:
                result.degradations.append(
                    self.embedding.degradation or "embedding_unavailable"
                )
        elif use_emb:
            result.degradations.append("embedding_not_configured")

        if result.hits_emb:
            result.hits_fused = reciprocal_rank_fusion(
                [result.hits_bm25, result.hits_emb], k=self.rrf_k
            )
        else:
            result.hits_fused = list(result.hits_bm25)
            for h in result.hits_fused:
                h.source = "fused" if use_emb else "bm25"

        final = result.hits_fused
        if use_rerank:
            if self.reranker is None:
                result.degradations.append("rerank_not_configured")
            else:
                reranked, err = self.reranker.rerank(query, final[:recall], top_n=k)
                result.hits_reranked = reranked
                if err:
                    result.degradations.append(err)
                final = reranked
        else:
            final = final[:k]
            result.hits_reranked = []

        result.hits = final[:k]
        result.latency_s = round(time.perf_counter() - t0, 3)
        return result


def build_hybrid_retriever(
    rows: List[dict],
    rag_cfg: dict,
    *,
    encode_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    rerank_score_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    repo_root: Optional[Path] = None,
) -> HybridRetriever:
    """Build BM25 (+ optional embedding/rerank) from Train rows."""
    from .pipeline import BM25Index, plan_example_from_row  # noqa: WPS433

    mode = str(rag_cfg.get("mode", "legacy_bm25"))
    top_k = int(rag_cfg.get("top_k", 2))
    recall_k = int(rag_cfg.get("recall_k", 20))
    rrf_k = int(rag_cfg.get("rrf_k", 60))
    filter_by_type = bool(rag_cfg.get("filter_by_type", True))

    bm25 = BM25Index(
        k1=float(rag_cfg.get("bm25_k1", 1.2)),
        b=float(rag_cfg.get("bm25_b", 0.75)),
    )
    emb_cfg = rag_cfg.get("embedding", {}) or {}
    cache_rel = emb_cfg.get("cache_dir", ".cache/sdc-or")
    root = repo_root or Path(__file__).resolve().parent.parent
    cache_dir = (root / cache_rel).resolve() if cache_rel else None

    emb: Optional[EmbeddingIndex] = None
    need_emb = mode in ("agentic_hybrid", "agentic_hybrid_rerank")
    if need_emb or encode_fn is not None:
        emb = EmbeddingIndex(
            model_name=str(emb_cfg.get("model", "sentence-transformers/all-MiniLM-L6-v2")),
            cache_dir=cache_dir,
            encode_fn=encode_fn,
        )

    for row in rows:
        text = corpus_text_from_row(row)
        meta = {
            "instance_id": row.get("instance_id"),
            "problem_type": row.get("Problem Type"),
            "query": row.get("Query"),
            "data_plan_example": plan_example_from_row(row),
        }
        bm25.add(text, meta)
        if emb is not None:
            emb.add(text, meta)
    bm25.build()
    if emb is not None:
        emb.build()

    reranker = None
    rr_cfg = rag_cfg.get("rerank", {}) or {}
    if mode == "agentic_hybrid_rerank" or rerank_score_fn is not None:
        if rr_cfg.get("enabled", True) or rerank_score_fn is not None:
            reranker = CrossEncoderReranker(
                model_name=str(
                    rr_cfg.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                ),
                score_fn=rerank_score_fn,
            )

    return HybridRetriever(
        bm25=bm25,
        embedding=emb,
        reranker=reranker,
        mode=mode,
        top_k=top_k,
        recall_k=recall_k,
        rrf_k=rrf_k,
        filter_by_type=filter_by_type,
    )
