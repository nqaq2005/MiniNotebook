import hashlib
import logging
import math
import re
from typing import List, Optional, Protocol

from src.config import settings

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
        fastembed_model = "intfloat/multilingual-e5-small"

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
