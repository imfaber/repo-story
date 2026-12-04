"""Retrieval: BM25, optional BGE embeddings, and weighted RRF fusion.

BM25 is the zero-dependency default.  When ``sentence-transformers`` is
installed and the configured model is already cached (or downloads are
explicitly allowed), a dense index is built and fused with BM25 using
Reciprocal Rank Fusion.  The fallback is explicit in the run report.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .models import Chunk, RetrievalHit
from .text import tokenize

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BM25Index:
    """A small, inspectable BM25Okapi implementation."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = []
        for chunk in chunks:
            tokens = tokenize(chunk.contextual_text)
            # Field boost: heading and path terms are repeated once.
            tokens.extend(tokenize(f"{chunk.path} {chunk.heading}"))
            self.docs.append(tokens)
        self.doc_len = [len(doc) for doc in self.docs]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        self.tf = [Counter(doc) for doc in self.docs]
        doc_freq: Counter[str] = Counter()
        for doc in self.docs:
            doc_freq.update(set(doc))
        total = max(1, len(self.docs))
        self.idf: dict[str, float] = {
            token: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freq.items()
        }

    def search(
        self,
        query: str,
        k: int = 24,
        allowed: Callable[[Chunk], bool] | None = None,
    ) -> list[RetrievalHit]:
        query_tokens = tokenize(query, expand=True)
        if not query_tokens:
            return []
        scores: list[tuple[int, float]] = []
        for index, chunk in enumerate(self.chunks):
            if allowed and not allowed(chunk):
                continue
            tf = self.tf[index]
            doc_len = self.doc_len[index]
            score = 0.0
            for token in query_tokens:
                freq = tf.get(token, 0)
                if not freq:
                    continue
                idf = self.idf.get(token, 0.0)
                denominator = freq + self.k1 * (1.0 - self.b + self.b * doc_len / max(1.0, self.avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denominator
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievalHit(
                chunk=self.chunks[index],
                score=score,
                sparse_rank=rank,
                sparse_score=score,
            )
            for rank, (index, score) in enumerate(scores[:k], start=1)
        ]


def _hf_cache_has(model_name: str) -> bool:
    cache_roots = [
        Path(os.getenv("HF_HOME", "")) / "hub" if os.getenv("HF_HOME") else None,
        Path(os.getenv("HUGGINGFACE_HUB_CACHE", "")) if os.getenv("HUGGINGFACE_HUB_CACHE") else None,
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    folder = "models--" + model_name.replace("/", "--")
    for root in cache_roots:
        if root and (root / folder).exists():
            return True
    return False


class DenseIndex:
    """Optional sentence-transformers index with a JSON cache."""

    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str,
        cache_path: Path,
        allow_download: bool,
        batch_size: int = 32,
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.cache_path = cache_path
        self.vectors: list[list[float]] = []
        self._model = None
        self._load(allow_download, batch_size)

    def _load(self, allow_download: bool, batch_size: int) -> None:
        cached = self._load_cache()
        if cached is not None:
            self.vectors = cached
            return
        if not allow_download and not _hf_cache_has(self.model_name):
            raise RuntimeError(
                f"Embedding model '{self.model_name}' is not cached. "
                "Run with --allow-download or use --retrieval bm25."
            )
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed; use --retrieval bm25"
            ) from exc
        logger.info("Loading embedding model %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)
        texts = [chunk.contextual_text for chunk in self.chunks]
        matrix = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.vectors = [
            [round(float(value), 6) for value in row]
            for row in matrix
        ]
        self._save_cache()

    def _load_cache(self) -> list[list[float]] | None:
        if not self.cache_path.exists():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if payload.get("model") != self.model_name:
            return None
        if payload.get("chunk_ids") != [chunk.id for chunk in self.chunks]:
            return None
        vectors = payload.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != len(self.chunks):
            return None
        return vectors

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model_name,
            "chunk_ids": [chunk.id for chunk in self.chunks],
            "vectors": self.vectors,
        }
        self.cache_path.write_text(json.dumps(payload), encoding="utf-8")

    def _encode_query(self, query: str) -> list[float]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("sentence-transformers is not installed") from exc
            self._model = SentenceTransformer(self.model_name)
        text = BGE_QUERY_PREFIX + query if "bge" in self.model_name.lower() else query
        vector = self._model.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )[0]
        return [float(value) for value in vector]

    def search(
        self,
        query: str,
        k: int = 24,
        allowed: Callable[[Chunk], bool] | None = None,
    ) -> list[RetrievalHit]:
        query_vector = self._encode_query(query)
        scored: list[tuple[int, float]] = []
        for index, chunk in enumerate(self.chunks):
            if allowed and not allowed(chunk):
                continue
            vector = self.vectors[index]
            score = sum(a * b for a, b in zip(query_vector, vector))
            scored.append((index, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievalHit(
                chunk=self.chunks[index],
                score=score,
                dense_rank=rank,
                dense_score=score,
            )
            for rank, (index, score) in enumerate(scored[:k], start=1)
        ]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        settings: Settings,
        mode: str | None = None,
        allow_download: bool | None = None,
    ):
        self.chunks = chunks
        self.settings = settings
        requested = (mode or settings.retrieval_mode or "auto").lower()
        allow_download = settings.allow_model_download if allow_download is None else allow_download
        self.bm25 = BM25Index(chunks)
        self.dense: DenseIndex | None = None
        self.notes: list[str] = []
        self.requested_mode = requested

        wants_dense = requested in {"auto", "dense", "hybrid"}
        if wants_dense:
            try:
                self.dense = DenseIndex(
                    chunks,
                    settings.embedding_model,
                    settings.index_dir / "embeddings.json",
                    allow_download=allow_download,
                    batch_size=settings.embedding_batch_size,
                )
            except Exception as exc:  # optional dependency / missing cache
                self.notes.append(f"Dense retrieval unavailable: {exc}")
                logger.warning("Dense retrieval unavailable: %s", exc)

        if requested == "bm25":
            self.mode = "bm25"
        elif self.dense is not None:
            self.mode = "hybrid" if requested in {"auto", "hybrid"} else "dense"
        else:
            self.mode = "bm25"
            if requested != "bm25":
                self.notes.append(f"Fell back from '{requested}' to BM25.")

    @property
    def info(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "mode": self.mode,
            "chunks": len(self.chunks),
            "embedding_model": self.settings.embedding_model if self.dense else None,
            "dense_available": self.dense is not None,
            "notes": self.notes,
        }

    def search(
        self,
        query: str,
        k: int | None = None,
        kind: str | list[str] | None = None,
        path_prefix: str | None = None,
    ) -> list[RetrievalHit]:
        top_k = k or self.settings.top_k
        candidate_k = max(self.settings.candidate_k, top_k)

        def allowed(chunk: Chunk) -> bool:
            if kind:
                kinds = {kind} if isinstance(kind, str) else set(kind)
                if chunk.kind not in kinds:
                    return False
            if path_prefix and not chunk.path.startswith(path_prefix):
                return False
            return True

        sparse_hits = self.bm25.search(query, k=candidate_k, allowed=allowed)
        dense_hits = (
            self.dense.search(query, k=candidate_k, allowed=allowed)
            if self.dense is not None
            else []
        )

        fused: dict[str, RetrievalHit] = {}
        for hit in sparse_hits:
            fused[hit.chunk.id] = RetrievalHit(chunk=hit.chunk)
            fused[hit.chunk.id].sparse_rank = hit.sparse_rank
            fused[hit.chunk.id].sparse_score = hit.sparse_score
            fused[hit.chunk.id].score += self.settings.sparse_weight / (
                self.settings.rrf_k + (hit.sparse_rank or 1)
            )
        for hit in dense_hits:
            item = fused.setdefault(hit.chunk.id, RetrievalHit(chunk=hit.chunk))
            item.dense_rank = hit.dense_rank
            item.dense_score = hit.dense_score
            item.score += self.settings.dense_weight / (
                self.settings.rrf_k + (hit.dense_rank or 1)
            )

        query_tokens = set(tokenize(query, expand=True))
        for item in fused.values():
            field_text = f"{item.chunk.path} {item.chunk.heading}".lower()
            overlap = sum(1 for token in query_tokens if token in field_text)
            # Multiplicative so a path/heading match can overcome a dense chunk
            # that merely happens to mention the same vocabulary.
            item.score *= 1.0 + self.settings.path_boost * overlap

        ranked = sorted(fused.values(), key=lambda item: item.score, reverse=True)
        return ranked[:top_k]
