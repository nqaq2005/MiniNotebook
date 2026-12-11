import gc
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.config import settings

logger = logging.getLogger(__name__)

DEFAULT_QWEN_TEXT_EMBEDDING = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_QWEN_VL_EMBEDDING = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_QWEN_TEXT_RERANKER = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_QWEN_VL_RERANKER = "Qwen/Qwen3-VL-Reranker-2B"

_V1_DEFAULT_EMBEDDING = "BAAI/bge-small-en-v1.5"
_V1_DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


_VL_MODEL_RE = re.compile(r"(?:^|[-_/.])(?:vl|vision)(?:$|[-_/.0-9])", re.IGNORECASE)


def is_multimodal_qwen_model(model_name: str) -> bool:
    """Return True if the model name refers to a Vision-Language (VL) Qwen model."""
    return bool(_VL_MODEL_RE.search(model_name or ""))


def _require_ml_deps() -> Tuple[Any, Any]:
    """Lazily import torch and transformers so CPU/FastEmbed installs do not fail on import."""
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Qwen backends require PyTorch and Transformers. "
            "Install them with: pip install torch transformers pillow accelerate"
        ) from exc
    return torch, transformers


def _require_pil() -> Any:
    """Lazily import PIL.Image for multimodal image loading."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Multimodal Qwen-VL backends require Pillow. Install it with: pip install pillow"
        ) from exc
    return Image


def resolve_device(device: Optional[str] = None) -> str:
    """Resolve target compute device ('cuda' or 'cpu') from argument or settings."""
    target = (device or settings.model_device or "auto").strip().lower()
    if target != "auto":
        return target
    torch, _ = _require_ml_deps()
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_dtype(dtype: Optional[str] = None, device: str = "cpu") -> Any:
    """
    Resolve torch dtype safely across CPU, Colab T4 (fp16), and Ampere/Hopper (bf16).
    """
    torch, _ = _require_ml_deps()
    target = (dtype or settings.model_dtype or "auto").strip().lower()
    if target == "auto":
        if device == "cpu":
            return torch.float32
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    return mapping.get(target, torch.float32)


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    """Official Qwen3-Embedding last-token pooling supporting left and right padding."""
    torch, _ = _require_ml_deps()
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def _release_memory() -> None:
    """Run garbage collection and clear CUDA cache if available."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_rgb_image(image: Union[str, Path, Any]) -> Any:
    """Load an image path or PIL Image into RGB mode."""
    Image = _require_pil()
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    if hasattr(image, "convert"):
        return image.convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


class QwenEmbedder:
    """
    Dense embedder supporting both:
    - Text-only Qwen3-Embedding models (e.g. Qwen/Qwen3-Embedding-0.6B, 4B, 8B)
    - Multimodal Qwen3-VL-Embedding models (e.g. Qwen/Qwen3-VL-Embedding-2B, 8B)

    Implements EmbedderProtocol (`dimension`, `embed_documents`, `embed_query`)
    plus `embed_multimodal` for text + image items.
    """

    DEFAULT_QUERY_INSTRUCTION = (
        "Given a scientific search query, retrieve relevant academic paper passages"
    )

    def __init__(
        self,
        model_name: Optional[str] = None,
        multimodal: Optional[bool] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        max_length: int = 8192,
        batch_size: int = 8,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
    ):
        raw_name = (model_name or settings.embedding_model or "").strip()
        if multimodal is not None:
            self.multimodal = multimodal
        elif settings.embedding_backend.strip().lower() == "qwen_vl":
            self.multimodal = True
        elif raw_name and raw_name != _V1_DEFAULT_EMBEDDING:
            self.multimodal = is_multimodal_qwen_model(raw_name)
        else:
            self.multimodal = False

        if not raw_name or raw_name == _V1_DEFAULT_EMBEDDING:
            self.model_name = (
                DEFAULT_QWEN_VL_EMBEDDING if self.multimodal else DEFAULT_QWEN_TEXT_EMBEDDING
            )
        else:
            self.model_name = raw_name
            if self.multimodal and not is_multimodal_qwen_model(self.model_name):
                logger.warning(
                    "Model '%s' does not appear to be a Qwen-VL model; switching QwenEmbedder to text mode.",
                    self.model_name,
                )
                self.multimodal = False

        self.device_pref = device
        self.dtype_pref = dtype
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self.query_instruction = query_instruction

        self._device: Optional[str] = None
        self._dtype: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._processor: Any = None
        self._dim: Optional[int] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        torch, transformers = _require_ml_deps()
        self._device = resolve_device(self.device_pref)
        self._dtype = resolve_torch_dtype(self.dtype_pref, device=self._device)
        cache_dir = str(settings.models_cache_dir)

        logger.info(
            "Loading %s (multimodal=%s, device=%s, dtype=%s)",
            self.model_name,
            self.multimodal,
            self._device,
            self._dtype,
        )

        if self.multimodal:
            self._processor = transformers.AutoProcessor.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                trust_remote_code=True,
            )
            proc_tok = getattr(self._processor, "tokenizer", None)
            if proc_tok is not None:
                if getattr(proc_tok, "padding_side", None) != "left":
                    proc_tok.padding_side = "left"
                if getattr(proc_tok, "truncation_side", None) != "left":
                    proc_tok.truncation_side = "left"
            self._model = transformers.AutoModel.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                torch_dtype=self._dtype,
                trust_remote_code=True,
            )
        else:
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                padding_side="left",
                trust_remote_code=True,
            )
            self._model = transformers.AutoModel.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                torch_dtype=self._dtype,
                trust_remote_code=True,
            )

        self._model.to(self._device)
        self._model.eval()

        cfg = self._model.config
        hidden_size = getattr(cfg, "hidden_size", None)
        if hidden_size is None and hasattr(cfg, "text_config"):
            hidden_size = getattr(cfg.text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(f"Unable to determine embedding dimension for {self.model_name}")
        self._dim = int(hidden_size)

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def _encode_text_batch(self, texts: List[str]) -> List[List[float]]:
        self._ensure_loaded()
        if not texts:
            return []

        torch, _ = _require_ml_deps()
        import torch.nn.functional as F

        all_vecs: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if self.multimodal:
                assert self._processor is not None
                messages_batch = [
                    [{"role": "user", "content": [{"type": "text", "text": t}]}]
                    for t in batch
                ]
                rendered = [
                    self._processor.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    for msgs in messages_batch
                ]
                inputs = self._processor(
                    text=rendered,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
            else:
                assert self._tokenizer is not None
                inputs = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                pooled = _last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
                normalized = F.normalize(pooled.float(), p=2, dim=1)
                all_vecs.extend(normalized.cpu().tolist())

        return all_vecs

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Encode document passages into L2-normalized dense vectors."""
        return self._encode_text_batch(texts)

    def embed_query(self, text: str) -> List[float]:
        """Encode a search query with the Qwen3 instruction prefix."""
        formatted = f"Instruct: {self.query_instruction}\nQuery: {text}"
        vecs = self._encode_text_batch([formatted])
        return vecs[0] if vecs else []

    def embed_multimodal(self, items: List[Dict[str, Any]]) -> List[List[float]]:
        """
        Encode multimodal items of shape `{"text": str, "image": Optional[str | Path | PIL.Image]}`.
        Falls back to text-only embedding when `multimodal=False`.
        """
        if not items:
            return []
        if not self.multimodal:
            return self.embed_documents([str(item.get("text") or "") for item in items])

        self._ensure_loaded()
        assert self._processor is not None
        torch, _ = _require_ml_deps()
        import torch.nn.functional as F

        all_vecs: List[List[float]] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            rendered_texts: List[str] = []
            pil_images: List[Any] = []

            for item in batch:
                text = str(item.get("text") or "")
                img = item.get("image")
                content: List[Dict[str, Any]] = []
                if img is not None:
                    pil_images.append(_load_rgb_image(img))
                    content.append({"type": "image"})
                content.append({"type": "text", "text": text})

                rendered_texts.append(
                    self._processor.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

            proc_kwargs: Dict[str, Any] = {
                "text": rendered_texts,
                "padding": True,
                "truncation": True,
                "max_length": self.max_length,
                "return_tensors": "pt",
            }
            if pil_images:
                proc_kwargs["images"] = pil_images

            inputs = self._processor(**proc_kwargs)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                pooled = _last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
                normalized = F.normalize(pooled.float(), p=2, dim=1)
                all_vecs.extend(normalized.cpu().tolist())

        return all_vecs

    def unload(self) -> None:
        """Unload model weights from GPU/RAM to free VRAM (e.g. on Colab T4)."""
        self._model = None
        self._tokenizer = None
        self._processor = None
        _release_memory()


class QwenReranker:
    """
    Neural Cross-Encoder Reranker supporting:
    - Text-only Qwen3-Reranker models (e.g. Qwen/Qwen3-Reranker-0.6B, 4B, 8B)
    - Multimodal Qwen3-VL-Reranker models (e.g. Qwen/Qwen3-VL-Reranker-2B, 8B)

    Uses official Qwen3-Reranker binary log-softmax scoring over `yes` vs `no` tokens.
    """

    DEFAULT_INSTRUCTION = (
        "Given a scientific research query, retrieve relevant passages that answer the query"
    )
    _SYSTEM_PROMPT = (
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        'Note that the answer can only be "yes" or "no".'
    )
    _ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: Optional[str] = None,
        multimodal: Optional[bool] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        max_length: int = 4096,
        batch_size: int = 8,
        instruction: str = DEFAULT_INSTRUCTION,
    ):
        raw_name = (model_name or settings.reranker_model or "").strip()
        if multimodal is not None:
            self.multimodal = multimodal
        elif settings.reranker_backend.strip().lower() == "qwen_vl":
            self.multimodal = True
        elif raw_name and raw_name != _V1_DEFAULT_RERANKER:
            self.multimodal = is_multimodal_qwen_model(raw_name)
        else:
            self.multimodal = False

        if not raw_name or raw_name == _V1_DEFAULT_RERANKER:
            self.model_name = (
                DEFAULT_QWEN_VL_RERANKER if self.multimodal else DEFAULT_QWEN_TEXT_RERANKER
            )
        else:
            self.model_name = raw_name
            if self.multimodal and not is_multimodal_qwen_model(self.model_name):
                logger.warning(
                    "Model '%s' does not appear to be a Qwen-VL model; switching QwenReranker to text mode.",
                    self.model_name,
                )
                self.multimodal = False

        self.device_pref = device
        self.dtype_pref = dtype
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self.instruction = instruction

        self._device: Optional[str] = None
        self._dtype: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._processor: Any = None
        self._token_true_id: Optional[int] = None
        self._token_false_id: Optional[int] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        _, transformers = _require_ml_deps()
        self._device = resolve_device(self.device_pref)
        self._dtype = resolve_torch_dtype(self.dtype_pref, device=self._device)
        cache_dir = str(settings.models_cache_dir)

        logger.info(
            "Loading %s (multimodal=%s, device=%s, dtype=%s)",
            self.model_name,
            self.multimodal,
            self._device,
            self._dtype,
        )

        if self.multimodal:
            self._processor = transformers.AutoProcessor.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                trust_remote_code=True,
            )
            self._tokenizer = getattr(self._processor, "tokenizer", None)
            model_cls = getattr(
                transformers,
                "AutoModelForImageTextToText",
                transformers.AutoModelForCausalLM,
            )
            try:
                self._model = model_cls.from_pretrained(
                    self.model_name,
                    cache_dir=cache_dir,
                    torch_dtype=self._dtype,
                    trust_remote_code=True,
                )
            except Exception:
                self._model = transformers.AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    cache_dir=cache_dir,
                    torch_dtype=self._dtype,
                    trust_remote_code=True,
                )
        else:
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                padding_side="left",
                trust_remote_code=True,
            )
            self._model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                torch_dtype=self._dtype,
                trust_remote_code=True,
            )

        assert self._tokenizer is not None
        if getattr(self._tokenizer, "padding_side", None) != "left":
            self._tokenizer.padding_side = "left"
        # Keep truncation_side='right' and truncate only the <Document> text so system prompt,
        # <Query>, and assistant prefix are never clipped off the left.
        if getattr(self._tokenizer, "truncation_side", None) != "right":
            self._tokenizer.truncation_side = "right"

        self._token_false_id = self._tokenizer.convert_tokens_to_ids("no")
        self._token_true_id = self._tokenizer.convert_tokens_to_ids("yes")

        self._model.to(self._device)
        self._model.eval()

    def _truncate_document_for_budget(self, query: str, document: str) -> str:
        """Truncate only the document text so system prompt, query, and assistant suffix fit in max_length."""
        if not document or self._tokenizer is None:
            return document
        try:
            template_without_doc = self._format_text_prompt(query, "")
            overhead_ids = self._tokenizer.encode(template_without_doc, add_special_tokens=False)
            budget = max(64, self.max_length - len(overhead_ids) - 16)
            doc_ids = self._tokenizer.encode(document, add_special_tokens=False)
            if len(doc_ids) <= budget:
                return document
            return self._tokenizer.decode(doc_ids[:budget], skip_special_tokens=True)
        except Exception:
            return document

    def _format_text_prompt(self, query: str, document: str) -> str:
        return (
            f"<|im_start|>system\n{self._SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n<Instruct>: {self.instruction}\n"
            f"<Query>: {query}\n<Document>: {document}<|im_end|>\n"
            f"{self._ASSISTANT_PREFIX}"
        )

    def score_pairs(
        self,
        query: str,
        documents: List[str],
        image_paths: Optional[List[Optional[Union[str, Path, Any]]]] = None,
    ) -> List[float]:
        """
        Score `(query, document[, image])` pairs and return relevance probabilities in `[0.0, 1.0]`.
        """
        if not documents:
            return []

        self._ensure_loaded()
        torch, _ = _require_ml_deps()
        assert self._token_true_id is not None and self._token_false_id is not None

        scores: List[float] = []
        imgs = image_paths if image_paths is not None else [None] * len(documents)

        for start in range(0, len(documents), self.batch_size):
            doc_batch = documents[start : start + self.batch_size]
            img_batch = imgs[start : start + self.batch_size]

            if self.multimodal:
                assert self._processor is not None
                rendered_prompts: List[str] = []
                pil_images: List[Any] = []
                for doc, img in zip(doc_batch, img_batch):
                    safe_doc = self._truncate_document_for_budget(query, doc)
                    user_content: List[Dict[str, Any]] = []
                    if img is not None:
                        pil_images.append(_load_rgb_image(img))
                        user_content.append({"type": "image"})
                    user_content.append(
                        {
                            "type": "text",
                            "text": f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {safe_doc}",
                        }
                    )
                    messages = [
                        {"role": "system", "content": [{"type": "text", "text": self._SYSTEM_PROMPT}]},
                        {"role": "user", "content": user_content},
                    ]
                    rendered = self._processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    rendered_prompts.append(f"{rendered}<think>\n\n</think>\n\n")

                proc_kwargs: Dict[str, Any] = {
                    "text": rendered_prompts,
                    "padding": True,
                    "truncation": True,
                    "max_length": self.max_length,
                    "return_tensors": "pt",
                }
                if pil_images:
                    proc_kwargs["images"] = pil_images
                inputs = self._processor(**proc_kwargs)
            else:
                assert self._tokenizer is not None
                prompts = [
                    self._format_text_prompt(query, self._truncate_document_for_budget(query, doc))
                    for doc in doc_batch
                ]
                inputs = self._tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self._model(**inputs).logits[:, -1, :]
                true_logits = logits[:, self._token_true_id]
                false_logits = logits[:, self._token_false_id]
                stacked = torch.stack([false_logits, true_logits], dim=1).float()
                probs = torch.softmax(stacked, dim=1)[:, 1]
                scores.extend(probs.cpu().tolist())

        return [float(s) for s in scores]

    def unload(self) -> None:
        """Unload model weights from GPU/RAM to free VRAM (e.g. on Colab T4)."""
        self._model = None
        self._tokenizer = None
        self._processor = None
        _release_memory()
