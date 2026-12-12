import hashlib
import logging
import math
import re
import threading
import uuid
from typing import Any, Dict, List, Optional, Protocol
from rank_bm25 import BM25Okapi

from src.config import settings
from src.models.schemas import RetrievedPassage, SectionChunk

logger = logging.getLogger(__name__)


TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)


def tokenize_scientific_text(text: str) -> List[str]:
    """Tokenize academic text while preserving hyphenated terms like '4-bit', 'bge-m3', 'LoRA'."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


class EmbedderProtocol(Protocol):
    """Protocol for dense text embedding models."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...

    def embed_query(self, text: str) -> List[float]: ...


class HashingEmbedder:
    """
    Lightweight, deterministic feature-hashing embedder for fast unit testing
    and offline fallback when neural weights are not yet cached.
    """

    def __init__(self, dimension: int = 384):
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_single(self, text: str) -> List[float]:
        vec = [0.0] * self._dim
        tokens = tokenize_scientific_text(text)
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8"), usedforsecurity=False).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_single(text)


class FastEmbedder:
    """
    Production neural dense embedder powered by FastEmbed + ONNX Runtime
    (e.g., BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5).
    Caches ONNX weights in data/models_cache for fast offline reuse.
    """

    def __init__(self, model_name: str = settings.embedding_model):
        from fastembed import TextEmbedding

        self.model_name = model_name
        cache_dir = settings.models_cache_dir
        has_cached = any(cache_dir.glob("models--*"))
        try:
            self.model = TextEmbedding(
                model_name=model_name,
                cache_dir=str(cache_dir),
                local_files_only=has_cached,
            )
        except Exception:
            self.model = TextEmbedding(
                model_name=model_name,
                cache_dir=str(cache_dir),
                local_files_only=False,
            )
        sample_vec = next(self.model.embed(["dimension check"]))
        self._dim = len(sample_vec)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        vec = next(self.model.query_embed(text))
        return vec.tolist()


def get_default_embedder(
    in_memory: bool = False,
    backend: Optional[str] = None,
) -> EmbedderProtocol:
    """
    Return the configured production embedder (`fastembed`, `qwen`, or `qwen_vl`),
    falling back gracefully to FastEmbedder -> HashingEmbedder when offline or missing optional GPU deps.
    """
    if in_memory:
        return HashingEmbedder()

    active_backend = (backend or settings.embedding_backend or "fastembed").strip().lower()
    fell_back_from_qwen = False
    if active_backend in ("qwen", "qwen_vl"):
        try:
            from src.models.qwen_backends import QwenEmbedder

            embedder = QwenEmbedder(
                model_name=settings.embedding_model,
                multimodal=(active_backend == "qwen_vl"),
            )
            # Trigger lazy load check so missing torch/transformers falls back cleanly
            _ = embedder.dimension
            return embedder
        except Exception as exc:
            fell_back_from_qwen = True
            import warnings
            warnings.warn(
                f"[MiniNotebook Warning] Failed to initialize QwenEmbedder ({exc}). "
                "Falling back to FastEmbedder.",
                RuntimeWarning,
                stacklevel=2,
            )

    fastembed_model = settings.embedding_model
    if fell_back_from_qwen or "qwen" in (fastembed_model or "").lower():
        fastembed_model = "BAAI/bge-small-en-v1.5"

    try:
        return FastEmbedder(model_name=fastembed_model)
    except Exception as exc:
        import warnings
        warnings.warn(
            f"[MiniNotebook Warning] Failed to initialize FastEmbedder ({exc}). "
            "Falling back to HashingEmbedder for offline/test mode. "
            "Embeddings will not be semantically meaningful until fastembed is installed and model downloaded.",
            RuntimeWarning,
            stacklevel=2,
        )
        return HashingEmbedder()


class HybridVectorStore:
    """
    Hybrid Retrieval Store combining:
    1. Dense Vector Search (Qdrant local or in-memory with BGE ONNX embeddings)
    2. Sparse Lexical Search (BM25Okapi)
    3. Reciprocal Rank Fusion (RRF) to merge dense + lexical rankings
    """

    def __init__(
        self,
        embedder: Optional[EmbedderProtocol] = None,
        collection_name: str = settings.qdrant_collection_name,
        in_memory: bool = False,
        client: Optional[Any] = None,
    ):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.embedder: EmbedderProtocol = embedder or get_default_embedder(in_memory=in_memory)
        self.collection_name = collection_name

        self._local_path: Optional[str] = None
        if client is not None:
            self.client = client
        elif in_memory:
            self.client = QdrantClient(":memory:")
        else:
            self.client = None
            if settings.qdrant_url.strip():
                try:
                    probe = QdrantClient(url=settings.qdrant_url.strip(), timeout=3.0)
                    probe.collection_exists(self.collection_name)
                    probe.close()
                    self.client = QdrantClient(url=settings.qdrant_url.strip(), timeout=30.0)
                except Exception as e:
                    logger.warning(f"Cannot connect to Qdrant at {settings.qdrant_url} ({e}). Falling back to local storage.")
                    self.client = None

            if self.client is None:
                try:
                    self._local_path = str(settings.vector_db_dir)
                    self.client = QdrantClient(path=self._local_path)
                except RuntimeError as exc:
                    self._local_path = None
                    import warnings
                    warnings.warn(
                        f"[MiniNotebook Warning] Local storage at '{settings.vector_db_dir}' is locked ({exc}). "
                        "Falling back to ephemeral in-memory Qdrant. Data will not persist across restarts.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self.client = QdrantClient(":memory:")

        legacy_collection: Optional[str] = None
        target_dim = self.embedder.dimension
        if self.client.collection_exists(self.collection_name):
            existing_dim = self._existing_vector_size(self.collection_name)
            if existing_dim is not None and existing_dim != target_dim:
                legacy_collection = self.collection_name
                self.collection_name = f"{collection_name}_d{target_dim}"
                logger.warning(
                    "Qdrant collection '%s' has vector dimension %d, but active embedder '%s' uses %d. "
                    "Using '%s' instead.",
                    legacy_collection,
                    existing_dim,
                    type(self.embedder).__name__,
                    target_dim,
                    self.collection_name,
                )

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=target_dim,
                    distance=Distance.COSINE,
                ),
            )

        self._lock = threading.RLock()
        self.chunks_by_id: Dict[str, SectionChunk] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunk_ids: List[str] = []
        self._bm25_dirty: bool = False
        self._sync_bm25_from_qdrant()

        if legacy_collection and not self.chunks_by_id:
            self._migrate_from_collection(legacy_collection)

    def _existing_vector_size(self, name: str) -> Optional[int]:
        """Return the configured vector dimension of an existing Qdrant collection, or None on error."""
        try:
            info = self.client.get_collection(name)
            vectors = info.config.params.vectors
            if isinstance(vectors, dict):
                first = next(iter(vectors.values()), None)
                return getattr(first, "size", None)
            return getattr(vectors, "size", None)
        except Exception:
            return None

    def _migrate_from_collection(self, source_name: str, batch_size: int = 256) -> int:
        """Migrate stored payloads from a legacy collection into the active dimension-matched collection."""
        migrated_chunks: List[SectionChunk] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=source_name,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                if "chunk_id" in payload:
                    migrated_chunks.append(SectionChunk(**payload))
            if next_offset is None or not points:
                break
            offset = next_offset

        total = 0
        for i in range(0, len(migrated_chunks), batch_size):
            total += self.index_chunks(migrated_chunks[i : i + batch_size])
        if total:
            logger.info(
                "Migrated %d chunks from '%s' to '%s' (dim=%d).",
                total,
                source_name,
                self.collection_name,
                self.embedder.dimension,
            )
        return total

    def _sync_bm25_from_qdrant(self) -> None:
        """Rebuild in-memory chunks & BM25 index from stored Qdrant payloads with pagination."""
        with self._lock:
            reloaded: Dict[str, SectionChunk] = {}
            offset = None
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=1000,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in points:
                    payload = pt.payload or {}
                    if "chunk_id" in payload:
                        chunk = SectionChunk(**payload)
                        reloaded[chunk.chunk_id] = chunk
                if next_offset is None or not points:
                    break
                offset = next_offset
            self.chunks_by_id = reloaded
            self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        self._bm25_chunk_ids = list(self.chunks_by_id.keys())
        if not self._bm25_chunk_ids:
            self._bm25 = None
            self._bm25_dirty = False
            return
        corpus = [
            tokenize_scientific_text(
                f"{self.chunks_by_id[cid].paper_title} {self.chunks_by_id[cid].section_title} {self.chunks_by_id[cid].content}"
            )
            for cid in self._bm25_chunk_ids
        ]
        self._bm25 = BM25Okapi(corpus)
        self._bm25_dirty = False

    def _ensure_bm25(self) -> None:
        """Lazily rebuild BM25 only when dirty before search."""
        if self._bm25_dirty or (self.chunks_by_id and self._bm25 is None):
            self._rebuild_bm25()

    @staticmethod
    def _chunk_id_to_uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def index_chunks(self, chunks: List[SectionChunk]) -> int:
        """Index a list of SectionChunks into both Qdrant (dense) and BM25 (sparse)."""
        if not chunks:
            return 0

        from qdrant_client.models import PointStruct

        texts_to_embed = [
            f"{c.paper_title} | {c.section_title}\n{c.content}" for c in chunks
        ]
        vectors = self.embedder.embed_documents(texts_to_embed)

        points = [
            PointStruct(
                id=self._chunk_id_to_uuid(chunk.chunk_id),
                vector=vec,
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        with self._lock:
            self.client.upsert(collection_name=self.collection_name, points=points)

            for chunk in chunks:
                self.chunks_by_id[chunk.chunk_id] = chunk

            self._bm25_dirty = True
        return len(chunks)

    def reindex_all(self) -> int:
        """Re-compute dense embeddings for all currently stored chunks using the active embedder."""
        with self._lock:
            all_chunks = list(self.chunks_by_id.values())
        if not all_chunks:
            return 0
        return self.index_chunks(all_chunks)

    def delete_chunk_ids(self, chunk_ids: List[str]) -> int:
        """Delete specific chunk IDs from Qdrant and in-memory BM25 registry."""
        with self._lock:
            target_cids = [cid for cid in chunk_ids if cid in self.chunks_by_id]
            if not target_cids:
                return 0
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=[self._chunk_id_to_uuid(cid) for cid in target_cids],
            )
            for cid in target_cids:
                self.chunks_by_id.pop(cid, None)
            self._bm25_dirty = True
            return len(target_cids)

    def has_paper(self, paper_id: str) -> bool:
        """Thread-safe check whether any chunks exist for paper_id."""
        with self._lock:
            return any(c.paper_id == paper_id for c in self.chunks_by_id.values())

    def chunk_ids_for_paper(self, paper_id: str) -> List[str]:
        """Thread-safe snapshot of chunk IDs belonging to paper_id."""
        with self._lock:
            return [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]

    def close(self) -> None:
        """Close the underlying Qdrant client safely (needed before overwriting local SQLite files)."""
        with self._lock:
            if self._local_path and self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass
                self.client = None

    def reopen(self) -> None:
        """Reopen local Qdrant storage after external file sync (e.g. DriveSync pull) and reload BM25."""
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams
        with self._lock:
            if self._local_path:
                if self.client is not None:
                    try:
                        self.client.close()
                    except Exception:
                        pass
                self.client = QdrantClient(path=self._local_path)
                if not self.client.collection_exists(self.collection_name):
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=VectorParams(size=self.embedder.dimension, distance=Distance.COSINE),
                    )
            self._sync_bm25_from_qdrant()

    def delete_paper_chunks(self, paper_id: str) -> int:
        """Delete all chunks belonging to a specific paper_id from Qdrant and BM25."""
        with self._lock:
            return self.delete_chunk_ids(self.chunk_ids_for_paper(paper_id))

    def hybrid_search(
        self,
        query: str,
        top_k: int = settings.initial_top_k,
        paper_id_filter: Optional[str] = None,
        rrf_k: int = 60,
        mode: str = "hybrid",
    ) -> List[RetrievedPassage]:
        """
        Execute retrieval in one of three modes:
        - 'hybrid': Dense Vector Search (Qdrant) + Sparse Lexical Search (BM25) fused via RRF
        - 'dense': Dense Vector Search (Qdrant) only
        - 'sparse': Sparse Lexical Search (BM25) only
        """
        with self._lock:
            if not self.chunks_by_id:
                return []
            self._ensure_bm25()
            chunks_snapshot = dict(self.chunks_by_id)
            bm25_model = self._bm25
            bm25_ids = list(self._bm25_chunk_ids)

        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_filter = None
        if paper_id_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="paper_id",
                        match=MatchValue(value=paper_id_filter),
                    )
                ]
            )

        # 1. Dense Search via Qdrant
        dense_ranks: Dict[str, int] = {}
        dense_scores: Dict[str, float] = {}
        if mode in ("hybrid", "dense"):
            query_vec = self.embedder.embed_query(query)
            with self._lock:
                dense_res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vec,
                    query_filter=query_filter,
                    limit=top_k,
                    with_payload=True,
                ).points

            for rank_idx, pt in enumerate(dense_res):
                cid = (pt.payload or {}).get("chunk_id")
                if cid:
                    dense_ranks[cid] = rank_idx + 1
                    dense_scores[cid] = float(pt.score or 0.0)

        # 2. Sparse Lexical Search via BM25
        sparse_ranks: Dict[str, int] = {}
        sparse_scores: Dict[str, float] = {}
        if mode in ("hybrid", "sparse") and bm25_model is not None:
            query_tokens = tokenize_scientific_text(query)
            raw_bm25_scores = bm25_model.get_scores(query_tokens)
            scored_pairs = [
                (cid, float(score))
                for cid, score in zip(bm25_ids, raw_bm25_scores)
                if cid in chunks_snapshot and (paper_id_filter is None or chunks_snapshot[cid].paper_id == paper_id_filter)
            ]
            scored_pairs.sort(key=lambda x: x[1], reverse=True)
            for rank_idx, (cid, score) in enumerate(scored_pairs[:top_k]):
                sparse_ranks[cid] = rank_idx + 1
                sparse_scores[cid] = score

        # 3. Rank Fusion / Scoring
        candidate_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        fused_results: List[tuple[float, RetrievedPassage]] = []

        for cid in candidate_ids:
            chunk = chunks_snapshot.get(cid)
            if not chunk:
                continue
            rrf_score = 0.0
            if cid in dense_ranks:
                rrf_score += 1.0 / (rrf_k + dense_ranks[cid])
            if cid in sparse_ranks:
                rrf_score += 1.0 / (rrf_k + sparse_ranks[cid])

            passage = RetrievedPassage(
                chunk=chunk,
                dense_score=dense_scores.get(cid, 0.0),
                sparse_score=sparse_scores.get(cid, 0.0),
                rerank_score=rrf_score,
            )
            fused_results.append((rrf_score, passage))

        fused_results.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in fused_results[:top_k]]
