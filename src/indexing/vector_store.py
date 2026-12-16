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
    (e.g., intfloat/multilingual-e5-large, BAAI/bge-small-en-v1.5).
    Caches ONNX weights in data/models_cache for fast offline reuse and applies
    required `query: ` / `passage: ` prefixes for E5-family models.
    """

    @staticmethod
    def _is_e5_model(model_name: str) -> bool:
        low = (model_name or "").lower()
        return "/e5-" in low or "-e5-" in low or low.endswith("-e5") or "multilingual-e5" in low

    def _format_passage(self, text: str) -> str:
        s = str(text or "")
        if self._is_e5 and not s.lstrip().lower().startswith("passage:"):
            return f"passage: {s}"
        return s

    def _format_query(self, text: str) -> str:
        s = str(text or "")
        if self._is_e5 and not s.lstrip().lower().startswith("query:"):
            return f"query: {s}"
        return s

    def __init__(self, model_name: str = settings.embedding_model):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._is_e5 = self._is_e5_model(model_name)
        cache_dir = settings.models_cache_dir
        slug_part = model_name.split("/")[-1].lower()
        has_cached = any(slug_part in p.name.lower() for p in cache_dir.glob("models--*"))
        try:
            self.model = TextEmbedding(
                model_name=model_name,
                cache_dir=str(cache_dir),
                local_files_only=has_cached,
            )
        except ValueError as exc:
            msg = str(exc).lower()
            if has_cached and ("could not load model" in msg or "from any source" in msg):
                self.model = TextEmbedding(
                    model_name=model_name,
                    cache_dir=str(cache_dir),
                    local_files_only=False,
                )
            else:
                # Unsupported model name in fastembed — fail immediately instead of retrying
                raise
        except Exception:
            self.model = TextEmbedding(
                model_name=model_name,
                cache_dir=str(cache_dir),
                local_files_only=False,
            )
        sample_vec = next(iter(self.model.embed([self._format_passage("dimension check")])))
        self._dim = len(sample_vec)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        formatted = [self._format_passage(t) for t in texts]
        return [vec.tolist() for vec in self.model.embed(formatted)]

    def embed_query(self, text: str) -> List[float]:
        vec = next(iter(self.model.query_embed(self._format_query(text))))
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
        fastembed_model = "intfloat/multilingual-e5-large"

    try:
        return FastEmbedder(model_name=fastembed_model)
    except ValueError as exc:
        msg = str(exc).lower()
        if "could not load model" not in msg and "from any source" not in msg:
            raise ValueError(
                f"Unsupported FastEmbed model '{fastembed_model}': {exc}. "
                "Use a model from fastembed.TextEmbedding.list_supported_models() "
                "(e.g., 'intfloat/multilingual-e5-large' or 'BAAI/bge-small-en-v1.5') "
                "or set EMBEDDING_BACKEND=qwen."
            ) from exc
        fallback_exc: Exception = exc
    except Exception as exc:
        fallback_exc = exc

    import warnings
    warnings.warn(
        f"[MiniNotebook Warning] Failed to initialize FastEmbedder ({fallback_exc}). "
        "Falling back to HashingEmbedder for offline/test mode. "
        "Embeddings will not be semantically meaningful until fastembed is installed and model downloaded.",
        RuntimeWarning,
        stacklevel=2,
    )
    fallback_emb = HashingEmbedder()
    fallback_emb._is_auto_fallback = True  # type: ignore[attr-defined]
    return fallback_emb
