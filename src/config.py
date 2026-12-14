import os
from pathlib import Path
from typing import Optional
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Ensure localhost, 127.0.0.1, and host.docker.internal are bypassed by system proxies (prevents 403 on local Ollama/Docker)
for _var in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_var, "")
    if _cur:
        tokens = [t.strip() for t in _cur.split(",") if t.strip()]
        for h in ("localhost", "127.0.0.1", "host.docker.internal", "ollama"):
            if h not in tokens:
                tokens.append(h)
        os.environ[_var] = ",".join(tokens)
    else:
        os.environ[_var] = "localhost,127.0.0.1,host.docker.internal,ollama"

# Suppress TensorFlow/oneDNN stderr info banners that raganything/MinerU misclassifies as errors
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for MiniNotebook (AI Literature Review & Citation Graph Assistant)."""

    # API Keys
    gemini_api_key: str = ""
    openai_api_key: str = ""
    custom_api_key: str = ""

    # Model & Custom Endpoint Settings
    # llm_provider: "gemini", "ollama", or "custom" (OpenAI-compatible /v1/chat/completions: Ollama, vLLM, LiteLLM, OpenRouter)
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = ""
    llm_timeout_seconds: float = 300.0
    # reasoning_effort for thinking models: "low", "medium", "high", or "off"
    llm_reasoning_effort: str = "off"
    # Response language: "vi" (Tiếng Việt) or "en" (English)
    llm_language: str = "vi"
    # 0 = do not send max_tokens (let the server decide)
    llm_max_tokens: int = 0
    # Prompt budget: fewer / shorter passages => faster prefill & time-to-first-token
    llm_max_context_passages: int = 6
    llm_context_chars_per_passage: int = 1500
    embedding_model: str = "intfloat/multilingual-e5-large"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Engine & Model Backends
    # Active RAG engine (LightRAG + RAG-Anything Multimodal Graph-RAG)
    rag_engine: str = "lightrag"
    # embedding_backend / reranker_backend: "fastembed" (ONNX CPU), "qwen" (Qwen3 text), "qwen_vl" (Qwen3-VL multimodal)
    embedding_backend: str = "fastembed"
    reranker_backend: str = "fastembed"
    model_device: str = "auto"  # "auto", "cuda", "cpu"
    model_dtype: str = "auto"   # "auto", "bf16", "fp16", "fp32"

    # LightRAG + RAG-Anything Settings
    lightrag_working_dir: Path = BASE_DIR / "data" / "lightrag_storage"
    lightrag_query_mode: str = "hybrid"  # "local", "global", "hybrid", "mix", "naive"
    # None => auto (0 for local Ollama to avoid 2x LLM calls & context overflow, 1 for cloud APIs)
    lightrag_max_gleaning: Optional[int] = None
    # 0 => auto (600s for local Ollama -> 1200s worker timeout; 240s for cloud APIs)
    lightrag_llm_timeout: int = 0
    # Max output tokens per LightRAG extraction call when llm_max_tokens=0 (prevents 4B local models looping)
    lightrag_max_tokens: int = 2048
    # Allow writes when auto-falling back to HashingEmbedder (False protects production indexes)
    allow_hashing_embedder_writes: bool = False
    rag_anything_parser: str = "mineru"  # "mineru" or "docling"
    rag_anything_enable_image: bool = True
    rag_anything_enable_table: bool = True
    # Default False: LaTeX equations are already preserved as text in chunks; enabling triggers 1-2 extra LLM calls per equation
    rag_anything_enable_equation: bool = False
    # ArXiv HTML-first ingestion (faster & cleaner LaTeX/tables than PDF OCR; auto-falls back to PDF)
    arxiv_prefer_html: bool = True
    arxiv_html_download_images: bool = True
    # Dedicated VLM overrides for image/chart understanding (empty => reuse llm_model / llm_base_url)
    vlm_model: str = ""
    vlm_base_url: str = ""

    # Google Colab / Drive Persistence (empty => disabled)
    drive_sync_dir: str = ""
    drive_sync_debounce_seconds: float = 5.0
    drive_sync_include_models: bool = False

    # Root data directory; unset storage paths below are derived from it (e.g. DATA_DIR=/content/mininotebook_data on Colab)
    data_dir: Path = BASE_DIR / "data"

    # Storage Paths
    raw_pdf_dir: Path = BASE_DIR / "data" / "raw_pdfs"
    parsed_md_dir: Path = BASE_DIR / "data" / "parsed_md"
    models_cache_dir: Path = BASE_DIR / "data" / "models_cache"
    citation_graph_path: Path = BASE_DIR / "data" / "citation_graph" / "graph.json"

    # Retrieval & Chunking Parameters
    # chunking_mode: "parent_child" (small 900-char child for dense/rerank + 3000-char parent for LightRAG/LLM) or "flat"
    chunking_mode: str = "parent_child"
    chunk_parent_max_chars: int = 3000
    chunk_child_max_chars: int = 900
    chunk_max_chars: int = 1800
    chunk_overlap_chars: int = 200
    initial_top_k: int = 20
    rerank_top_k: int = 5

    # Security & Server Settings
    # Optional Bearer/X-API-Key token for /api/* routes (recommended when exposing via tunnel/Colab)
    api_auth_token: str = ""
    # Comma-separated allowed CORS origins (default localhost only; set "*" explicitly if needed)
    cors_allow_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    # Allow client-supplied private/loopback LLM URLs beyond server-configured LLM_BASE_URL / Ollama
    allow_private_llm_urls: bool = False
    trust_remote_code: bool = False

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _derive_paths_from_data_dir(self) -> "Settings":
        if not Path(self.data_dir).is_absolute():
            self.data_dir = (BASE_DIR / self.data_dir).resolve()
        derived = [
            ("raw_pdf_dir", "raw_pdfs"),
            ("parsed_md_dir", "parsed_md"),
            ("models_cache_dir", "models_cache"),
            ("citation_graph_path", "citation_graph/graph.json"),
            ("lightrag_working_dir", "lightrag_storage"),
        ]
        for field_name, relative in derived:
            cur = Path(getattr(self, field_name))
            # Treat default relative .env.example values ('data/<relative>') as derived from data_dir
            # Comparing Path objects directly preserves explicit '../data/<relative>' overrides.
            is_example_default = not cur.is_absolute() and cur == Path("data") / relative
            if field_name not in self.model_fields_set or is_example_default:
                setattr(self, field_name, Path(self.data_dir) / relative)
            elif not cur.is_absolute():
                setattr(self, field_name, (BASE_DIR / cur).resolve())
        return self

    def ensure_dirs(self) -> None:
        """Ensure all local data directories exist."""
        self.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
        self.parsed_md_dir.mkdir(parents=True, exist_ok=True)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)
        self.citation_graph_path.parent.mkdir(parents=True, exist_ok=True)
        self.lightrag_working_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
