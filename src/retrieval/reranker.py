import logging
import math
from pathlib import Path
from typing import List, Optional

from src.config import settings
from src.indexing.vector_store import tokenize_scientific_text
from src.models.schemas import RetrievedPassage

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Re-ranks retrieved candidate passages using an ONNX Cross-Encoder model via FastEmbed
    (e.g., Xenova/ms-marco-MiniLM-L-6-v2 or BAAI/bge-reranker-base), with graceful fallback
    to calibrated lexical + RRF re-scoring when running in unit-test or offline mode.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        use_cross_encoder: bool = True,
        backend: Optional[str] = None,
    ):
        self.model_name = model_name or settings.reranker_model
        self.use_cross_encoder = use_cross_encoder
        self.backend = (backend or settings.reranker_backend or "fastembed").strip().lower()
        self._cross_encoder = None
        self._qwen_reranker = None

        if self.use_cross_encoder:
            fell_back_from_qwen = False
            if self.backend in ("qwen", "qwen_vl"):
                try:
                    from src.models.qwen_backends import QwenReranker

                    qr = QwenReranker(
                        model_name=self.model_name,
                        multimodal=(self.backend == "qwen_vl"),
                    )
                    qr._ensure_loaded()
                    self._qwen_reranker = qr
                    self.model_name = qr.model_name
                except Exception as exc:
                    fell_back_from_qwen = True
                    import warnings
                    warnings.warn(
                        f"[MiniNotebook Warning] Failed to initialize QwenReranker ({exc}). "
                        "Falling back to FastEmbed ONNX CrossEncoder.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            if self._qwen_reranker is None:
                try:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    cache_dir = settings.models_cache_dir
                    # Default to fast 85MB ONNX CrossEncoder if falling back from Qwen or legacy uncached bge-reranker-base
                    target_model = self.model_name
                    if fell_back_from_qwen or "qwen" in (target_model or "").lower():
                        target_model = "Xenova/ms-marco-MiniLM-L-6-v2"
                        self.model_name = target_model
                    elif (
                        target_model == "BAAI/bge-reranker-base"
                        and not any((cache_dir / "models--BAAI--bge-reranker-base" / "snapshots").rglob("*.onnx"))
                    ):
                        target_model = "Xenova/ms-marco-MiniLM-L-6-v2"
                        self.model_name = target_model

                    slug = f"models--{target_model.replace('/', '--')}"
                    is_cached = any((cache_dir / slug / "snapshots").rglob("*.onnx"))
                    self._cross_encoder = TextCrossEncoder(
                        model_name=target_model,
                        cache_dir=str(cache_dir),
                        local_files_only=is_cached,
                    )
                except Exception as exc:
                    logger.warning("FastEmbed CrossEncoder init failed (%s); falling back to lexical reranker.", exc)
                    self._cross_encoder = None

    @property
    def is_active(self) -> bool:
        """True if any neural reranker (Qwen or FastEmbed ONNX) is loaded and available."""
        return self._qwen_reranker is not None or self._cross_encoder is not None

    def unload(self) -> None:
        """Release GPU/RAM weights when using QwenReranker."""
        if self._qwen_reranker is not None:
            self._qwen_reranker.unload()

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))

    def rerank(
        self,
        query: str,
        passages: List[RetrievedPassage],
        top_k: int = settings.rerank_top_k,
    ) -> List[RetrievedPassage]:
        """Re-score and sort passages by neural cross-encoder + hybrid signals."""
        if not passages:
            return []

        if self._qwen_reranker is not None or self._cross_encoder is not None:
            docs = [f"{p.chunk.paper_title} | {p.chunk.section_title}\n{p.chunk.content}" for p in passages]
            if self._qwen_reranker is not None:
                img_paths = [
                    p.chunk.image_path if (p.chunk.image_path and Path(p.chunk.image_path).is_file()) else None
                    for p in passages
                ]
                if any(img_paths):
                    try:
                        raw_scores = self._qwen_reranker.score_pairs(
                            query=query, documents=docs, image_paths=img_paths
                        )
                    except TypeError:
                        raw_scores = self._qwen_reranker.score_pairs(query=query, documents=docs)
                else:
                    raw_scores = self._qwen_reranker.score_pairs(query=query, documents=docs)
                probs = [float(s) for s in raw_scores]
            else:
                probs = [self._sigmoid(float(s)) for s in self._cross_encoder.rerank(query=query, documents=docs)]
            max_sparse = max((p.sparse_score for p in passages), default=0.0) or 1.0
            for passage, ce_prob in zip(passages, probs):
                norm_sparse = passage.sparse_score / max_sparse if passage.sparse_score > 0 else 0.0
                passage.rerank_score = 0.70 * ce_prob + 0.20 * norm_sparse + 0.10 * float(passage.rerank_score)
        else:
            q_tokens = tokenize_scientific_text(query)
            q_set = set(q_tokens)
            q_bigrams = {f"{q_tokens[i]}_{q_tokens[i+1]}" for i in range(len(q_tokens) - 1)}

            max_sparse = max((p.sparse_score for p in passages), default=0.0) or 1.0
            max_dense = max((p.dense_score for p in passages), default=0.0) or 1.0

            for passage in passages:
                title_tokens = set(tokenize_scientific_text(passage.chunk.paper_title))
                sec_tokens = set(tokenize_scientific_text(passage.chunk.section_title))
                body_tokens = tokenize_scientific_text(passage.chunk.content)
                d_set = title_tokens | sec_tokens | set(body_tokens)
                d_bigrams = {
                    f"{body_tokens[i]}_{body_tokens[i+1]}" for i in range(len(body_tokens) - 1)
                }

                token_overlap = len(q_set & d_set) / max(len(q_set), 1)
                title_overlap = len(q_set & title_tokens) / max(len(q_set), 1)
                bigram_overlap = len(q_bigrams & d_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0

                norm_sparse = passage.sparse_score / max_sparse if passage.sparse_score > 0 else 0.0
                norm_dense = passage.dense_score / max_dense if passage.dense_score > 0 else 0.0

                passage.rerank_score = (
                    float(passage.rerank_score)
                    + 0.45 * token_overlap
                    + 0.35 * title_overlap
                    + 0.25 * bigram_overlap
                    + 0.30 * norm_sparse
                    + 0.15 * norm_dense
                )

        ranked = sorted(passages, key=lambda p: p.rerank_score, reverse=True)
        return ranked[:top_k]
