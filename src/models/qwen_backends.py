import gc
import inspect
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

_V1_DEFAULT_EMBEDDING = ("BAAI/bge-small-en-v1.5", "intfloat/multilingual-e5-large", "intfloat/multilingual-e5-small")
_V1_DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
_VL_MODEL_RE = re.compile(r"(?:^|[-_/.])(?:vl|vision)(?:$|[-_/.0-9])", re.IGNORECASE)


def is_multimodal_qwen_model(model_name: str) -> bool:
    """Return True if the model name refers to a Vision-Language (VL) Qwen model."""
    return bool(_VL_MODEL_RE.search(model_name or ""))


def _require_ml_deps() -> Tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Qwen backends require PyTorch and Transformers. "
            "Install them with: pip install torch transformers pillow accelerate"
        ) from exc
    return torch, transformers


def _load_rgb_image(image: Union[str, Path, Any]) -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Multimodal Qwen-VL backends require Pillow. Install: pip install pillow") from exc
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    if hasattr(image, "convert"):
        return image.convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def resolve_device(device: Optional[str] = None) -> str:
    target = (device or settings.model_device or "auto").strip().lower()
    if target != "auto":
        return target
    torch, _ = _require_ml_deps()
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_dtype(dtype: Optional[str] = None, device: str = "cpu") -> Any:
    torch, _ = _require_ml_deps()
    target = (dtype or settings.model_dtype or "auto").strip().lower()
    if target == "auto":
        if device == "cpu":
            return torch.float32
        return torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    mapping = {
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp16": torch.float16, "float16": torch.float16,
        "fp32": torch.float32, "float32": torch.float32,
    }
    return mapping.get(target, torch.float32)


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    torch, _ = _require_ml_deps()
    if attention_mask[:, -1].sum() == attention_mask.shape[0]:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    return last_hidden_states[torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device), seq_lens]


def _release_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_pretrained_with_dtype(
    model_cls: Any,
    source: str,
    cache_dir: Optional[str],
    dtype: Any,
    trust_remote_code: bool,
) -> Any:
    """Load a transformers model using `dtype=` (new) with fallback to `torch_dtype=` (legacy)."""
    kw: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if cache_dir:
        kw["cache_dir"] = cache_dir
    try:
        return model_cls.from_pretrained(source, dtype=dtype, **kw)
    except TypeError:
        return model_cls.from_pretrained(source, torch_dtype=dtype, **kw)


def _load_processor_resilient(
    transformers_mod: Any,
    model_name: str,
    cache_dir: str,
    trust_remote_code: bool,
) -> Tuple[Any, str]:
    """
    Load AutoProcessor, working around HF Hub chat_template.jinja PathLike(NoneType) errors
    (observed on Qwen3-VL-Reranker-2B) by resolving a local snapshot directory first.
    Returns (processor, resolved_model_source).
    """
    try:
        proc = transformers_mod.AutoProcessor.from_pretrained(
            model_name, cache_dir=cache_dir, trust_remote_code=trust_remote_code
        )
        return proc, model_name
    except TypeError as exc:
        if "PathLike" not in str(exc) and "NoneType" not in str(exc):
            raise
        if Path(model_name).exists():
            raise
        logger.warning(
            "AutoProcessor.from_pretrained('%s') hit PathLike/NoneType error; retrying from local snapshot.",
            model_name,
        )
        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(model_name, cache_dir=cache_dir)
        proc = transformers_mod.AutoProcessor.from_pretrained(
            local_dir, trust_remote_code=trust_remote_code
        )
        return proc, local_dir


def _resolve_model_and_mode(
    raw_name: str,
    v1_default: Union[str, Tuple[str, ...]],
    text_default: str,
    vl_default: str,
    backend_setting: str,
    multimodal: Optional[bool],
    cls_name: str,
) -> Tuple[str, bool]:
    v1_defaults = (v1_default,) if isinstance(v1_default, str) else tuple(v1_default)
    is_default_model = (not raw_name) or (raw_name in v1_defaults)
    if multimodal is not None:
        is_mm = multimodal
    elif (backend_setting or "").strip().lower() == "qwen_vl":
        is_mm = True
    elif not is_default_model:
        is_mm = is_multimodal_qwen_model(raw_name)
    else:
        is_mm = False

    if is_default_model:
        return (vl_default if is_mm else text_default), is_mm
    if is_mm and not is_multimodal_qwen_model(raw_name):
        logger.warning("Model '%s' does not appear to be Qwen-VL; switching %s to text mode.", raw_name, cls_name)
        is_mm = False
    return raw_name, is_mm


class QwenEmbedder:
    """Dense embedder supporting Qwen3-Embedding (text) and Qwen3-VL-Embedding (multimodal)."""

    DEFAULT_QUERY_INSTRUCTION = "Given a scientific search query, retrieve relevant academic paper passages"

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
        raw = (model_name or settings.embedding_model or "").strip()
        self.model_name, self.multimodal = _resolve_model_and_mode(
            raw, _V1_DEFAULT_EMBEDDING, DEFAULT_QWEN_TEXT_EMBEDDING,
            DEFAULT_QWEN_VL_EMBEDDING, settings.embedding_backend, multimodal, "QwenEmbedder",
        )
        self.device_pref, self.dtype_pref = device, dtype
        self.max_length, self.batch_size = max_length, max(1, batch_size)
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
        _, transformers = _require_ml_deps()
        self._device = resolve_device(self.device_pref)
        self._dtype = resolve_torch_dtype(self.dtype_pref, device=self._device)
        cache_dir = str(settings.models_cache_dir)

        model_source = self.model_name
        if self.multimodal:
            self._processor, model_source = _load_processor_resilient(
                transformers, self.model_name, cache_dir, settings.trust_remote_code
            )
            proc_tok = getattr(self._processor, "tokenizer", None)
            if proc_tok is not None:
                proc_tok.padding_side = "left"
                proc_tok.truncation_side = "left"
            # Qwen3-VL-Embedding checkpoints store weights under `model.language_model.*` / `model.visual.*`
            # (matching Qwen3VLForConditionalGeneration / AutoModelForImageTextToText). Loading via AutoModel
            # directly leaves language_model weights randomly initialized.
            vl_cls = (
                getattr(transformers, "AutoModelForImageTextToText", None)
                or getattr(transformers, "AutoModelForMultimodalLM", None)
            )
            if vl_cls is None:
                raise ImportError("Qwen3-VL requires transformers>=4.57.0 with AutoModelForImageTextToText.")
            loaded = _load_pretrained_with_dtype(
                vl_cls, model_source, None if model_source != self.model_name else cache_dir,
                self._dtype, settings.trust_remote_code,
            )
            self._model = getattr(loaded, "model", loaded)
        else:
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=cache_dir, padding_side="left", trust_remote_code=settings.trust_remote_code
            )
            self._model = _load_pretrained_with_dtype(
                transformers.AutoModel, self.model_name, cache_dir, self._dtype, settings.trust_remote_code
            )
        self._model.to(self._device)
        self._model.eval()

        cfg = self._model.config
        hidden = getattr(cfg, "hidden_size", None) or getattr(getattr(cfg, "text_config", None), "hidden_size", None)
        if hidden is None:
            raise ValueError(f"Unable to determine embedding dimension for {self.model_name}")
        self._dim = int(hidden)

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def _run_pool_normalize(self, inputs: Dict[str, Any]) -> List[List[float]]:
        torch, _ = _require_ml_deps()
        import torch.nn.functional as F
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs)
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None:
                out = self._model(**inputs, output_hidden_states=True)
                hidden = out.hidden_states[-1]
            pooled = _last_token_pool(hidden, inputs["attention_mask"])
            return F.normalize(pooled.float(), p=2, dim=1).cpu().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        all_vecs: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if self.multimodal:
                assert self._processor is not None
                rendered = [
                    self._processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": t}]}], tokenize=False, add_generation_prompt=True)
                    for t in batch
                ]
                inputs = self._processor(text=rendered, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            else:
                assert self._tokenizer is not None
                inputs = self._tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            all_vecs.extend(self._run_pool_normalize(inputs))
        return all_vecs

    def embed_query(self, text: str) -> List[float]:
        vecs = self.embed_documents([f"Instruct: {self.query_instruction}\nQuery: {text}"])
        return vecs[0] if vecs else []

    def embed_multimodal(self, items: List[Dict[str, Any]]) -> List[List[float]]:
        if not items:
            return []
        if not self.multimodal:
            return self.embed_documents([str(item.get("text") or "") for item in items])
        self._ensure_loaded()
        assert self._processor is not None
        all_vecs: List[List[float]] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            rendered, pil_images = [], []
            for item in batch:
                content: List[Dict[str, Any]] = []
                if item.get("image") is not None:
                    pil_images.append(_load_rgb_image(item["image"]))
                    content.append({"type": "image"})
                content.append({"type": "text", "text": str(item.get("text") or "")})
                rendered.append(self._processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
            kw: Dict[str, Any] = {"text": rendered, "padding": True, "truncation": True, "max_length": self.max_length, "return_tensors": "pt"}
            if pil_images:
                kw["images"] = pil_images
            all_vecs.extend(self._run_pool_normalize(self._processor(**kw)))
        return all_vecs

    def unload(self) -> None:
        self._model = self._tokenizer = self._processor = None
        _release_memory()


class QwenReranker:
    """Neural Cross-Encoder Reranker for Qwen3-Reranker and Qwen3-VL-Reranker."""

    DEFAULT_INSTRUCTION = "Given a scientific search query, retrieve relevant academic paper passages that answer the query"
    _SYSTEM_PROMPT = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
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
        raw = (model_name or settings.reranker_model or "").strip()
        self.model_name, self.multimodal = _resolve_model_and_mode(
            raw, _V1_DEFAULT_RERANKER, DEFAULT_QWEN_TEXT_RERANKER,
            DEFAULT_QWEN_VL_RERANKER, settings.reranker_backend, multimodal, "QwenReranker",
        )
        self.device_pref, self.dtype_pref = device, dtype
        self.max_length, self.batch_size = max_length, max(1, batch_size)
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

        if self.multimodal:
            self._processor, model_source = _load_processor_resilient(
                transformers, self.model_name, cache_dir, settings.trust_remote_code
            )
            self._tokenizer = getattr(self._processor, "tokenizer", None)
            eff_cache = None if model_source != self.model_name else cache_dir
            if self._tokenizer is None:
                tok_kw: Dict[str, Any] = {"trust_remote_code": settings.trust_remote_code}
                if eff_cache:
                    tok_kw["cache_dir"] = eff_cache
                self._tokenizer = transformers.AutoTokenizer.from_pretrained(model_source, **tok_kw)
            model_cls = (
                getattr(transformers, "AutoModelForImageTextToText", None)
                or getattr(transformers, "AutoModelForMultimodalLM", None)
                or transformers.AutoModelForCausalLM
            )
            try:
                self._model = _load_pretrained_with_dtype(
                    model_cls, model_source, eff_cache, self._dtype, settings.trust_remote_code
                )
            except Exception:
                self._model = _load_pretrained_with_dtype(
                    transformers.AutoModelForCausalLM, model_source, eff_cache, self._dtype, settings.trust_remote_code
                )
        else:
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=cache_dir, padding_side="left", trust_remote_code=settings.trust_remote_code
            )
            self._model = _load_pretrained_with_dtype(
                transformers.AutoModelForCausalLM, self.model_name, cache_dir, self._dtype, settings.trust_remote_code
            )

        assert self._tokenizer is not None
        self._tokenizer.padding_side = "left"
        self._tokenizer.truncation_side = "right"
        self._token_false_id = self._tokenizer.convert_tokens_to_ids("no")
        self._token_true_id = self._tokenizer.convert_tokens_to_ids("yes")
        self._model.to(self._device)
        self._model.eval()

    def _format_text_prompt(self, query: str, document: str) -> str:
        return (
            f"<|im_start|>system\n{self._SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n<Instruct>: {self.instruction}\n"
            f"<Query>: {query}\n<Document>: {document}<|im_end|>\n"
            f"{self._ASSISTANT_PREFIX}"
        )

    def _truncate_query_and_document(
        self, query: str, document: str, extra_reserved_tokens: int = 0
    ) -> Tuple[str, str]:
        if self._tokenizer is None:
            return query, document
        try:
            framing = len(self._tokenizer.encode(self._format_text_prompt("", ""), add_special_tokens=False))
            if self.max_length <= framing + 2:
                raise ValueError(
                    f"max_length ({self.max_length}) is too small for prompt framing ({framing} tokens)."
                )
            avail = self.max_length - framing - extra_reserved_tokens - 4
            if avail <= 0:
                return "", ""
            q_ids = self._tokenizer.encode(query, add_special_tokens=False) if query else []
            max_q = min(len(q_ids), max(1, avail // 3)) if q_ids else 0
            safe_q = (
                query
                if len(q_ids) <= max_q
                else self._tokenizer.decode(q_ids[:max_q], skip_special_tokens=True)
            )
            q_used = min(len(q_ids), max_q)
            doc_budget = max(0, avail - q_used)
            doc_ids = self._tokenizer.encode(document, add_special_tokens=False) if document else []
            safe_doc = (
                document
                if len(doc_ids) <= doc_budget
                else (self._tokenizer.decode(doc_ids[:doc_budget], skip_special_tokens=True) if doc_budget > 0 else "")
            )
            return safe_q, safe_doc
        except ValueError:
            raise
        except Exception:
            return query, document

    def _truncate_document_for_budget(self, query: str, document: str) -> str:
        _, safe_doc = self._truncate_query_and_document(query, document)
        return safe_doc

    def score_pairs(
        self,
        query: str,
        documents: List[str],
        image_paths: Optional[List[Optional[Union[str, Path, Any]]]] = None,
    ) -> List[float]:
        if not documents:
            return []
        if image_paths is not None and len(image_paths) != len(documents):
            raise ValueError(
                f"image_paths length ({len(image_paths)}) must match documents length ({len(documents)})."
            )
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
                rendered, pil_images = [], []
                for doc, img in zip(doc_batch, img_batch, strict=False):
                    pil_img = None
                    if img is not None:
                        try:
                            pil_img = _load_rgb_image(img)
                        except (OSError, ValueError) as exc:
                            logger.warning("Skipping unreadable figure image '%s' during rerank (%s); using text-only scoring.", img, exc)
                            pil_img = None
                    img_tok_reserve = 0
                    if pil_img is not None:
                        pil_images.append(pil_img)
                        try:
                            probe_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ""}]}]
                            probe_txt = self._processor.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=False)
                            probe_in = self._processor(text=[probe_txt], images=[pil_img], return_tensors="pt")
                            img_tok_reserve = int(probe_in["input_ids"].shape[1])
                        except Exception:
                            img_tok_reserve = 1024
                    safe_q, safe_doc = self._truncate_query_and_document(
                        query, doc, extra_reserved_tokens=img_tok_reserve
                    )
                    content: List[Dict[str, Any]] = []
                    if pil_img is not None:
                        content.append({"type": "image"})
                    content.append({"type": "text", "text": f"<Instruct>: {self.instruction}\n<Query>: {safe_q}\n<Document>: {safe_doc}"})
                    msgs = [{"role": "system", "content": [{"type": "text", "text": self._SYSTEM_PROMPT}]}, {"role": "user", "content": content}]
                    rendered.append(f"{self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)}<think>\n\n</think>\n\n")
                kw: Dict[str, Any] = {"text": rendered, "padding": True, "truncation": True, "max_length": self.max_length, "return_tensors": "pt"}
                if pil_images:
                    kw["images"] = pil_images
                inputs = self._processor(**kw)
            else:
                assert self._tokenizer is not None
                prompts = [self._format_text_prompt(*self._truncate_query_and_document(query, doc)) for doc in doc_batch]
                inputs = self._tokenizer(prompts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")

            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            supports_logits_to_keep = False
            try:
                fwd_params = inspect.signature(self._model.forward).parameters
                supports_logits_to_keep = "logits_to_keep" in fwd_params
            except (TypeError, ValueError, AttributeError):
                supports_logits_to_keep = False
            with torch.no_grad():
                if supports_logits_to_keep:
                    try:
                        logits = self._model(**inputs, logits_to_keep=1).logits[:, -1, :]
                    except TypeError:
                        logits = self._model(**inputs).logits[:, -1, :]
                else:
                    logits = self._model(**inputs).logits[:, -1, :]
                stacked = torch.stack([logits[:, self._token_false_id], logits[:, self._token_true_id]], dim=1).float()
                scores.extend(torch.softmax(stacked, dim=1)[:, 1].cpu().tolist())
        return [float(s) for s in scores]

    def unload(self) -> None:
        self._model = self._tokenizer = self._processor = None
        _release_memory()
