"""Hybrid retrieval: BM25 + multi-field embeddings + RRF + optional cross-encoder rerank."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .structure_fields import (
    STRUCTURE_FIELD_NAMES,
    join_structure_fields,
    structure_doc_from_row,
)

# NOTE: do not import pipeline at module top-level — pipeline imports this module.


# Data structures


@dataclass
class RetrievalHit:
    score: float
    meta: dict
    source: str = "bm25"  # bm25 | emb | emb_query | emb_bindings | emb_constraints | fused | rerank


@dataclass
class RetrievalResult:
    hits: List[RetrievalHit] = field(default_factory=list)
    hits_bm25: List[RetrievalHit] = field(default_factory=list)
    hits_emb: List[RetrievalHit] = field(default_factory=list)
    hits_emb_query: List[RetrievalHit] = field(default_factory=list)
    hits_emb_bindings: List[RetrievalHit] = field(default_factory=list)
    hits_emb_constraints: List[RetrievalHit] = field(default_factory=list)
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
                    "source": h.source,
                }
                for h in hits[:n]
            ]

        return {
            "retrieval_mode": self.mode,
            "retrieval_query": truncate_query[:500] if truncate_query else "",
            "hits_bm25": _brief(self.hits_bm25),
            "hits_emb": _brief(self.hits_emb),
            "hits_emb_query": _brief(self.hits_emb_query),
            "hits_emb_bindings": _brief(self.hits_emb_bindings),
            "hits_emb_constraints": _brief(self.hits_emb_constraints),
            "hits_fused": _brief(self.hits_fused),
            "hits_reranked": _brief(self.hits_reranked),
            "refine_used_examples": self.instance_ids(),
            "retrieval_degradations": list(self.degradations),
            "retrieve_latency_s": self.latency_s,
        }


# RRF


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


# Embedding index (local sentence-transformers + FAISS, with graceful degrade)


class EmbeddingIndex:
    """Dense retrieval over a single text field."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Optional[Path] = None,
        encode_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        field_name: str = "default",
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._encode_fn = encode_fn
        self.field_name = field_name
        self.texts: List[str] = []
        self.meta: List[dict] = []
        self._vectors: Optional[np.ndarray] = None
        self._faiss = None
        self._model = None
        self._model_lock = threading.Lock()
        self.degradation: Optional[str] = None
        self.available = False

    def add(self, text: str, meta: dict) -> None:
        self.texts.append(text)
        self.meta.append(meta)

    def _corpus_hash(self) -> str:
        blob = json.dumps(
            {"model": self.model_name, "field": self.field_name, "texts": self.texts},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def _cache_paths(self) -> Tuple[Path, Path]:
        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        h = self._corpus_hash()
        return (
            self.cache_dir / f"emb_{self.field_name}_{h}.npy",
            self.cache_dir / f"emb_{self.field_name}_{h}.meta.json",
        )

    def _lazy_model(self):
        if self._encode_fn is not None:
            return None
        with self._model_lock:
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
                        json.dumps(
                            {
                                "n": len(self.texts),
                                "model": self.model_name,
                                "field": self.field_name,
                            }
                        ),
                        encoding="utf-8",
                    )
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
            fetch = min(max(top_k * 5, top_k), len(self.texts))
            scores, idxs = self._faiss.search(q, fetch)
            candidates = list(zip(scores[0].tolist(), idxs[0].tolist()))
        else:
            sims = (self._vectors @ q[0]).tolist()
            candidates = sorted(enumerate(sims), key=lambda x: -x[1])
            candidates = [(s, i) for i, s in candidates]

        hits: List[RetrievalHit] = []
        for score, i in candidates:
            if i < 0 or i >= len(self.meta):
                continue
            meta = self.meta[i]
            if exclude and meta.get("instance_id") in exclude:
                continue
            hits.append(
                RetrievalHit(
                    score=float(score),
                    meta=meta,
                    source=f"emb_{self.field_name}" if self.field_name != "default" else "emb",
                )
            )
            if len(hits) >= top_k:
                break
        return hits


class MultiFieldEmbeddingIndex:
    """Three independent dense indexes: query / bindings / constraints."""

    FIELD_NAMES = STRUCTURE_FIELD_NAMES

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Optional[Path] = None,
        encode_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ):
        self.indexes: Dict[str, EmbeddingIndex] = {
            name: EmbeddingIndex(
                model_name=model_name,
                cache_dir=cache_dir,
                encode_fn=encode_fn,
                field_name=name,
            )
            for name in self.FIELD_NAMES
        }

    def add(self, fields: dict, meta: dict) -> None:
        for name in self.FIELD_NAMES:
            self.indexes[name].add(str(fields.get(name, "")), meta)

    def build(self) -> bool:
        ok_any = False
        for idx in self.indexes.values():
            if idx.build():
                ok_any = True
        return ok_any

    @property
    def available(self) -> bool:
        return any(idx.available for idx in self.indexes.values())

    @property
    def degradations(self) -> List[str]:
        out = []
        for name, idx in self.indexes.items():
            if idx.degradation:
                out.append(f"{name}:{idx.degradation}")
        return out

    def search_field(
        self,
        field: str,
        query: str,
        top_k: int = 20,
        exclude_ids: Optional[Sequence[Any]] = None,
    ) -> List[RetrievalHit]:
        idx = self.indexes.get(field)
        if idx is None:
            return []
        return idx.search(query, top_k=top_k, exclude_ids=exclude_ids)

    def search_all(
        self,
        fields: dict,
        top_k: int = 20,
        exclude_ids: Optional[Sequence[Any]] = None,
    ) -> Dict[str, List[RetrievalHit]]:
        out: Dict[str, List[RetrievalHit]] = {}
        for name in self.FIELD_NAMES:
            q = str(fields.get(name, ""))
            if not q.strip():
                out[name] = []
                continue
            idx = self.indexes[name]
            if not idx.available:
                out[name] = []
                continue
            out[name] = idx.search(q, top_k=top_k, exclude_ids=exclude_ids)
        return out


# Cross-encoder reranker


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        score_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.model_name = model_name
        self._score_fn = score_fn
        self._model = None
        self._lock = threading.Lock()
        self.degradation: Optional[str] = None
        self.available = score_fn is not None

    def _lazy_model(self):
        with self._lock:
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
                sdoc = h.meta.get("structure_doc") or {}
                if sdoc:
                    docs.append(join_structure_fields(sdoc))
                else:
                    docs.append(
                        " ".join(
                            [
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
                with self._lock:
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
            fallback = [
                RetrievalHit(score=h.score, meta=h.meta, source="fused")
                for h in hits[:top_n]
            ]
            return fallback, msg


# Hybrid retriever


def corpus_text_from_row(row: dict) -> str:
    """Deprecated: use structure_doc_from_row + join_structure_fields."""
    from .structure_fields import join_structure_fields as _join

    return _join(structure_doc_from_row(row))


class HybridRetriever:
    """Unified retriever: legacy single-vector or multi-field hybrid modes."""

    VALID_MODES = (
        "legacy_bm25",
        "agentic_bm25",
        "agentic_hybrid",
        "agentic_hybrid_rerank",
        "agentic_multifield_rerank",
    )

    def __init__(
        self,
        bm25: Any,
        embedding: Optional[EmbeddingIndex] = None,
        multifield: Optional[MultiFieldEmbeddingIndex] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        mode: str = "legacy_bm25",
        top_k: int = 2,
        recall_k: int = 20,
        rrf_k: int = 60,
        filter_by_type: bool = False,
    ):
        self.bm25 = bm25
        self.embedding = embedding
        self.multifield = multifield
        self.reranker = reranker
        self.mode = mode if mode in self.VALID_MODES else "legacy_bm25"
        self.top_k = top_k
        self.recall_k = recall_k
        self.rrf_k = rrf_k
        self.filter_by_type = filter_by_type

    def retrieve(
        self,
        query: Union[str, dict],
        *,
        type_filter: Optional[str] = None,
        exclude_id: Any = None,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.top_k
        exclude = [exclude_id] if exclude_id is not None else None
        result = RetrievalResult(mode=self.mode)
        recall = max(self.recall_k, k)

        if isinstance(query, dict):
            fields = query
            bm25_q = join_structure_fields(fields)
            ce_q = bm25_q
        else:
            fields = {"query": str(query), "bindings": "", "constraints": ""}
            bm25_q = str(query)
            ce_q = bm25_q

        bm25_raw = self.bm25.search(
            bm25_q, top_k=recall, type_filter=None, exclude_ids=exclude
        )
        result.hits_bm25 = [
            RetrievalHit(score=s, meta=m, source="bm25") for s, m in bm25_raw
        ]

        use_multifield = self.mode == "agentic_multifield_rerank"
        use_emb = self.mode in ("agentic_hybrid", "agentic_hybrid_rerank") or use_multifield
        use_rerank = self.mode in ("agentic_hybrid_rerank", "agentic_multifield_rerank")

        emb_lists: List[List[RetrievalHit]] = []

        if use_multifield and self.multifield is not None:
            if not self.multifield.available:
                for idx in self.multifield.indexes.values():
                    if not idx.available and idx.degradation is None:
                        idx.build()
            if self.multifield.available:
                by_field = self.multifield.search_all(
                    fields, top_k=recall, exclude_ids=exclude
                )
                result.hits_emb_query = by_field.get("query") or []
                result.hits_emb_bindings = by_field.get("bindings") or []
                result.hits_emb_constraints = by_field.get("constraints") or []
                emb_lists = [
                    result.hits_emb_query,
                    result.hits_emb_bindings,
                    result.hits_emb_constraints,
                ]
                result.hits_emb = (
                    result.hits_emb_query
                    + result.hits_emb_bindings
                    + result.hits_emb_constraints
                )
            else:
                for d in self.multifield.degradations:
                    result.degradations.append(d)
        elif use_emb and self.embedding is not None:
            if not self.embedding.available and self.embedding.degradation is None:
                self.embedding.build()
            if self.embedding.available:
                qtext = fields.get("query") if isinstance(query, dict) else str(query)
                result.hits_emb = self.embedding.search(
                    str(qtext), top_k=recall, exclude_ids=exclude
                )
                emb_lists = [result.hits_emb]
            else:
                result.degradations.append(
                    self.embedding.degradation or "embedding_unavailable"
                )
        elif use_emb:
            result.degradations.append("embedding_not_configured")

        ranked_for_rrf = [result.hits_bm25] + emb_lists
        non_empty = [lst for lst in ranked_for_rrf if lst]
        if len(non_empty) > 1:
            result.hits_fused = reciprocal_rank_fusion(non_empty, k=self.rrf_k)
        elif non_empty:
            result.hits_fused = list(non_empty[0])
            for h in result.hits_fused:
                h.source = "fused" if use_emb else "bm25"
        else:
            result.hits_fused = []

        final = result.hits_fused
        if use_rerank:
            if self.reranker is None:
                result.degradations.append("rerank_not_configured")
            else:
                reranked, err = self.reranker.rerank(ce_q, final[:recall], top_n=k)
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
    query_char_limit: int = 300,
) -> HybridRetriever:
    """Build BM25 (+ optional multi-field embedding/rerank) from Train rows."""
    from .pipeline import BM25Index, plan_example_from_row  # noqa: WPS433

    mode = str(rag_cfg.get("mode", "agentic_multifield_rerank"))
    top_k = int(rag_cfg.get("top_k", 2))
    recall_k = int(rag_cfg.get("recall_k", 20))
    rrf_k = int(rag_cfg.get("rrf_k", 60))
    filter_by_type = bool(rag_cfg.get("filter_by_type", False))

    bm25 = BM25Index(
        k1=float(rag_cfg.get("bm25_k1", 1.2)),
        b=float(rag_cfg.get("bm25_b", 0.75)),
    )
    emb_cfg = rag_cfg.get("embedding", {}) or {}
    cache_rel = emb_cfg.get("cache_dir", ".cache/sdc-or")
    root = repo_root or Path(__file__).resolve().parent.parent
    cache_dir = (root / cache_rel).resolve() if cache_rel else None
    model_name = str(emb_cfg.get("model", "sentence-transformers/all-MiniLM-L6-v2"))

    emb: Optional[EmbeddingIndex] = None
    multifield: Optional[MultiFieldEmbeddingIndex] = None
    use_multifield = mode == "agentic_multifield_rerank"
    need_emb = mode in ("agentic_hybrid", "agentic_hybrid_rerank") or use_multifield

    if use_multifield or encode_fn is not None:
        multifield = MultiFieldEmbeddingIndex(
            model_name=model_name,
            cache_dir=cache_dir,
            encode_fn=encode_fn,
        )
    elif need_emb:
        emb = EmbeddingIndex(
            model_name=model_name,
            cache_dir=cache_dir,
            encode_fn=encode_fn,
        )

    for row in rows:
        sdoc = structure_doc_from_row(row, query_char_limit=query_char_limit)
        meta = {
            "instance_id": row.get("instance_id"),
            "source": row.get("source"),
            "query": row.get("Query"),
            "structure_doc": sdoc,
            "data_plan_example": plan_example_from_row(row),
        }
        bm25.add(join_structure_fields(sdoc), meta)
        if multifield is not None:
            multifield.add(sdoc, meta)
        elif emb is not None:
            emb.add(sdoc.get("query", ""), meta)
    bm25.build()
    if multifield is not None:
        multifield.build()
    elif emb is not None:
        emb.build()

    reranker = None
    rr_cfg = rag_cfg.get("rerank", {}) or {}
    if mode in ("agentic_hybrid_rerank", "agentic_multifield_rerank") or rerank_score_fn:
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
        multifield=multifield,
        reranker=reranker,
        mode=mode,
        top_k=top_k,
        recall_k=recall_k,
        rrf_k=rrf_k,
        filter_by_type=filter_by_type,
    )
