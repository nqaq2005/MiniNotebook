# MiniNotebook Functions & Modules Reference

Tài liệu tham chiếu chi tiết cho từng module, lớp, phương thức và hàm trong toàn bộ mã nguồn Python của **MiniNotebook v0.20**.

---

## 1. Cấu hình (`src/config.py`)

### `class Settings(BaseSettings)`
Quản lý cấu hình tập trung nạp từ `.env` và biến môi trường. Module tự động thêm `localhost,127.0.0.1,host.docker.internal` vào `NO_PROXY`/`no_proxy` và đặt `TF_ENABLE_ONEDNN_OPTS=0`, `TF_CPP_MIN_LOG_LEVEL=3` để tránh banner TensorFlow làm hỏng trình phân tích MinerU.

- `_derive_paths_from_data_dir() -> Settings`: Validator tự động suy ra `raw_pdf_dir`, `parsed_md_dir`, `models_cache_dir`, `citation_graph_path`, `lightrag_working_dir` từ `data_dir` nếu người dùng không ghi đè riêng.
- `ensure_dirs() -> None`: Tạo sẵn toàn bộ thư mục dữ liệu cục bộ nếu chưa tồn tại.

---

## 2. Schema dữ liệu & Model Backends (`src/models/`)

### `src/models/schemas.py`
- `class PaperMetadata(BaseModel)`: Siêu dữ liệu bài báo (`paper_id`, `title`, `authors`, `abstract`, `published_date`, `pdf_url`, `local_pdf_path`, `categories`, `citation_count`, `references`).
- `class SectionChunk(BaseModel)`: Phân đoạn văn bản theo mục (`chunk_id`, `paper_id`, `paper_title`, `section_title`, `page_numbers`, `content`, `token_estimate`, `image_path: Optional[str]`).
- `class RetrievedPassage(BaseModel)`: Kết quả truy xuất gồm `chunk`, `retrieval_score`, `rerank_score`.
  - `citation_tag -> str` *(property)*: Sinh thẻ trích dẫn chuẩn dạng `[paper_id: section_title, p.X]`.
- `class SynthesisResponse(BaseModel)`: Câu trả lời cuối cùng gồm `question`, `sub_queries`, `answer`, `citations`, `related_papers_from_graph`, `is_grounded`.

### `src/models/qwen_backends.py`
Các hàm hỗ trợ nạp mô hình PyTorch/Transformers cho dòng Qwen3 và Qwen3-VL:
- `is_multimodal_qwen_model(model_name: str) -> bool`: Nhận diện model Vision-Language (`-vl-`, `vl-embedding`, `vl-reranker`).
- `resolve_device(device: Optional[str] = None) -> str`: Chọn `"cuda"` nếu có GPU, ngược lại `"cpu"`.
- `resolve_torch_dtype(dtype: Optional[str] = None, device: str = "cpu")`: Tự động chọn `bfloat16`/`float16` trên CUDA hoặc `float32` trên CPU.
- `_load_pretrained_with_dtype(model_cls, source, cache_dir, dtype, trust_remote_code)`: Nạp model ưu tiên tham số `dtype=` mới, tự fallback sang `torch_dtype=` cho bản `transformers` cũ.
- `_load_processor_resilient(transformers_mod, model_name, cache_dir, trust_remote_code) -> Tuple[Any, str]`: Nạp `AutoProcessor`, tự động fallback sang `huggingface_hub.snapshot_download` khi gặp lỗi `PathLike(NoneType)` với `chat_template.jinja`.
- `_last_token_pool(last_hidden_states, attention_mask)` & `_release_memory()`: Pooling token cuối chuẩn Qwen3 và giải phóng VRAM/RAM.

#### `class QwenEmbedder`
Hỗ trợ cả `Qwen3-Embedding` (text) và `Qwen3-VL-Embedding` (nạp qua `AutoModelForImageTextToText` và tách backbone `.model` để tránh trọng số chưa khởi tạo).
- `__init__(model_name, multimodal, device, dtype, max_length=8192, batch_size=8, query_instruction=...)`
- `dimension -> int` *(property)*: Số chiều vector embedding (lazy-load nếu cần).
- `embed_documents(texts: List[str]) -> List[List[float]]`: Mã hóa lô văn bản tài liệu.
- `embed_query(text: str) -> List[float]`: Mã hóa câu truy vấn kèm `query_instruction`.
- `embed_multimodal(items: List[Dict[str, Any]]) -> List[List[float]]`: Mã hóa danh sách mục kết hợp `text` và `image` (dành cho gọi trực tiếp).
- `unload() -> None`: Giải phóng trọng số khỏi GPU/RAM.

#### `class QwenReranker`
Cross-encoder chấm điểm cặp `(query, document)` cho `Qwen3-Reranker` và `Qwen3-VL-Reranker` (dựa trên xác suất softmax giữa token `yes` và `no`).
- `__init__(model_name, multimodal, device, dtype, max_length=4096, batch_size=8, instruction=...)`
- `score_pairs(query: str, documents: List[str], image_paths: Optional[List[...]] = None) -> List[float]`: Trả về xác suất liên quan `[0, 1]` cho từng tài liệu; khi ở chế độ multimodal và có `image_paths`, tự động nạp ảnh RGB đưa vào `AutoProcessor`.
- `unload() -> None`: Giải phóng VRAM/RAM.

---

## 3. Nạp & Phân tích tài liệu (`src/ingestion/`)

### `src/ingestion/arxiv_fetcher.py` — `class ArxivFetcher`
- `normalize_arxiv_id(raw_id: str) -> str`: Chuẩn hóa URL/ID ArXiv, bỏ hậu tố phiên bản `vN`.
- `extract_arxiv_id_from_work(work: Dict) -> Optional[str]`: Trích xuất ArXiv ID từ bản ghi OpenAlex.
- `reconstruct_openalex_abstract(inverted_index) -> str`: Tái tạo abstract từ `abstract_inverted_index`.
- `search_papers(query: str, max_results: int = 5) -> List[PaperMetadata]`: Tìm trên ArXiv; tự động fallback sang OpenAlex rồi Semantic Scholar khi bị rate-limit (`429`/`503`).
- `search_papers_openalex_fallback(query, max_results)` & `search_papers_semantic_scholar_fallback(query, max_results)`: Tìm kiếm dự phòng qua OpenAlex và Semantic Scholar.
- `_assert_public_http_url(url: str) -> None`: Chặn SSRF (kiểm tra scheme `http/https`, phân giải DNS, chặn loopback/private/link-local/CGNAT/metadata).
- `download_pdf(paper: PaperMetadata) -> Path`: Tải PDF theo từng bước redirect có kiểm tra SSRF, giới hạn dung lượng 100 MB, kiểm tra magic bytes `%PDF-` và tự retry.
- `enrich_citations_openalex(paper: PaperMetadata) -> PaperMetadata`: Bổ sung số lượt trích dẫn và danh sách `references` từ OpenAlex.

### `src/ingestion/pdf_parser.py` — `class AcademicPDFParser`
- `parse_pdf_to_pages(pdf_path: Path, paper_id: str) -> List[Dict]`: Chuyển đổi PDF nhiều cột sang danh sách `{"page": int, "text": str}` bằng `PyMuPDF4LLM` (fallback sang `PyMuPDF` thuần nếu lỗi), đồng thời lưu bản Markdown vào `data/parsed_md/`.

### `src/ingestion/arxiv_html_parser.py` — `class ArxivHTMLParser`
- `fetch_and_parse(paper_id, output_dir=None, download_images=True) -> Optional[List[Dict]]`: Ưu tiên tải và bóc tách HTML LaTeXML (`https://arxiv.org/html/{id}`), giữ nguyên công thức LaTeX (`<math alttext="...">`), bảng Markdown và ảnh hình vẽ; trả về `None` để fallback sang PDF khi không có HTML.
- `parse_html(html_text, base_url="", image_dir=None, client=None, download_images=True) -> List[Dict]`: Bộ phân tích `_LatexmlContentParser` chuyển DOM LaTeXML thành `content_list` chuẩn RAG-Anything.

### `src/ingestion/chunker.py` — `class SectionAwareChunker`
- `__init__(max_chars=1800, overlap_chars=200, skip_references=True, chunking_mode=None, parent_max_chars=3000, child_max_chars=900)`
- `chunk_paper_with_parents(paper: PaperMetadata, pages_data: List[Dict]) -> Tuple[List[SectionChunk], Dict[str, str]]`: Tạo phân đoạn phân cấp (`Section > Subsection`) theo chế độ Parent-Child (Small-to-Big), theo dõi số trang từng chunk và tự bỏ `References`/`Bibliography`.
- `chunk_paper(paper: PaperMetadata, pages_data: List[Dict]) -> List[SectionChunk]`: Wrapper trả về danh sách `SectionChunk`.
- `_should_skip_section(section_title: str) -> bool`: Kiểm tra mục cần loại bỏ.
- `_split_text_with_overlap(text: str) -> List[str]`: Chia đoạn dài theo biên từ (`_tail_on_word_boundary`) và cắt đoạn quá khổ (`_slice_long_paragraph`) mà không làm đứt giữa từ.

### `src/ingestion/pipeline.py`
- `sanitize_local_paper_id(stem: str) -> str`: Chuẩn hóa tên tệp PDF cục bộ thành `paper_id` an toàn, thêm tiền tố `local_` nếu trùng định dạng ArXiv ID.
- `infer_pdf_title(pdf_path, pages_data, explicit_title=None) -> str`: Suy luận tiêu đề từ tham số truyền vào, dòng đầu tiên của Markdown hoặc tên tệp.
- `validate_paper_id(paper_id: str) -> str`: Kiểm tra `paper_id`, chặn path traversal (`..`, `\`, ký tự null).
- `cleanup_paper_disk_files(paper_id: str) -> None`: Xóa an toàn tệp PDF, Markdown và thư mục ảnh multimodal trong phạm vi `data/` (có kiểm tra `_is_within_dir`).

---

## 4. Lập chỉ mục & Đồ thị trích dẫn (`src/indexing/`)

### `src/indexing/vector_store.py`
- `tokenize_scientific_text(text: str) -> List[str]`: Tách từ học thuật, giữ nguyên thuật ngữ có gạch nối (vd. `4-bit`, `bge-m3`, `3d-gs`).
- `class EmbedderProtocol(Protocol)`: Giao diện chuẩn gồm `dimension`, `embed_documents(texts)` và `embed_query(text)`.
- `class HashingEmbedder`: Embedder băm tất định, không cần mạng/GPU (dùng cho unit test và offline fallback).
- `class FastEmbedder`: Embedder ONNX chạy CPU/local qua `fastembed`, tự nhận diện cache cục bộ.
- `get_default_embedder(in_memory: bool = False, backend: Optional[str] = None) -> EmbedderProtocol`: Factory trả về `QwenEmbedder` (`qwen`/`qwen_vl`), `FastEmbedder` (`fastembed`) hoặc fallback sang `HashingEmbedder`.

### `src/indexing/citation_graph.py` — `class CitationGraphStore`
Quản lý đồ thị trích dẫn có hướng bằng `NetworkX DiGraph` (thread-safe với `self._lock`).
- `add_paper(paper: PaperMetadata) -> None`: Thêm/cập nhật nút bài báo và các cạnh trích dẫn đi ra.
- `remove_paper(paper_id: str) -> None`: Xóa bài báo và cắt tỉa các nút tham chiếu ngoài không còn liên kết.
- `get_related_papers(paper_ids: List[str], limit: int = 10) -> List[str]`: Tìm bài báo liên quan qua quan hệ trích dẫn trực tiếp và đồng trích dẫn (co-citation).
- `save() -> None` & `load() -> None`: Lưu atomic (`.tmp` → `replace`) và nạp đồ thị JSON (tương thích cả khóa `links` và `edges`, tự sao lưu khi tệp hỏng).
- `get_stats() -> Dict[str, int]`: Trả về `total_nodes`, `ingested_papers`, `total_citation_edges`.
- `resolve_reference_titles(max_nodes: int = 40) -> int`: Giải mã hàng loạt OpenAlex ID (`W...`) thành tiêu đề bài báo đọc được và tự động hợp nhất (`_reconcile_alias_locked`) các nút `W...` trùng với bài báo ArXiv đã nạp trong kho.

---

## 5. Reranker (`src/retrieval/reranker.py`)

### `class CrossEncoderReranker`
- `__init__(model_name=None, use_cross_encoder=True, backend=None)`: Khởi tạo theo thứ tự ưu tiên `QwenReranker` (`qwen`/`qwen_vl`) → `FastEmbed` ONNX `TextCrossEncoder` → lexical fallback.
- `is_active -> bool` *(property)*: `True` nếu đang chạy reranker neural.
- `unload() -> None`: Giải phóng VRAM/RAM của `QwenReranker`.
- `rerank(query: str, passages: List[RetrievedPassage], top_k: int = 5) -> List[RetrievedPassage]`: Chấm điểm lại các đoạn ứng viên. Khi dùng `QwenReranker` và chunk có `image_path` tồn tại trên đĩa, tự động truyền `image_paths` để chấm điểm đa phương thức (văn bản + hình vẽ).

---

## 6. LightRAG + RAG-Anything Engine (`src/rag_engines/`)

Kiến trúc tách thành 6 deep modules:
- `src/rag_engines/lightrag_engine.py`: Điều phối `LightRAGEngine` (kết hợp `LightRAGIngestMixin`, `LightRAGQueryMixin`, callback LLM/VLM/embed, hỗ trợ đa lượt `history`, cô lập theo từng `NotebookWorkspace`).
- `src/rag_engines/loop_runner.py`: Event loop nền dùng chung (`_AsyncLoopRunner`), callback proxy an toàn deepcopy (`_EngineMethodProxy`), `ContextVar` theo dõi LLM/embedding role, semaphore Ollama và các shim/helper (`_doc_status_value`, `_is_delete_ok`).
- `src/rag_engines/ingest_mixin.py`: `LightRAGIngestMixin` triển khai nạp PDF/HTML đa phương thức theo batch, dọn tài liệu bị lỗi/hủy (`_cleanup_aborted_docs_async`), `reindex_paper_pdf()`, rollback và xóa bài báo.
- `src/rag_engines/query_mixin.py`: `LightRAGQueryMixin` triển khai truy vấn LightRAG, tái tạo passage Parent-Child (backfill theo parent duy nhất) và streaming tổng hợp.
- `src/rag_engines/sidecar_store.py`: `ChunkSidecarStore` quản lý atomic `mininotebook_chunks.json` (gồm `pending_deletions`, `source_files_by_paper`) và chuyển đổi `content_list` sang Parent-Child `SectionChunk`.
- `src/rag_engines/vlm_client.py`: Chuẩn hóa ảnh (`detect_image_mime_and_b64` kiểm tra magic bytes & sandbox đường dẫn), nhận diện Ollama local (`is_local_ollama`), cấu hình VLM (`build_vlm_llm_client`) và thực thi gọi VLM đa phương thức (`execute_vision_call`).

### Helpers nội bộ
- `_EngineMethodProxy`: Proxy async an toàn với `deepcopy`/`pickle` cho callback truyền vào LightRAG.
- `_AsyncLoopRunner`: Chạy event loop nền bền vững trên daemon thread riêng để cầu nối đồng bộ ↔ bất đồng bộ.
- `_detect_image_mime_and_b64(image_data) -> Optional[Tuple[str, str]]`: Chuẩn hóa ảnh (`bytes`, `Path`, data URL) sang `(mime_type, base64)`, kiểm tra sandbox đường dẫn ảnh.

### `class LightRAGEngine`
Engine Graph-RAG đa phương thức cốt lõi (kết hợp LightRAG + RAG-Anything + VLM + Chunk Sidecar).

- **Vòng đời & đồng bộ hóa**:
  - `close() -> None`: Gọi `finalize_storages()`, hủy đăng ký proxy và đóng event loop nền.
  - `reload_storage(flush_existing: bool = False) -> None`: Hủy handle `_lightrag`/`_rag_anything` cũ trong RAM dưới `_storage_io_lock` và nạp lại chunk sidecar; mặc định `flush_existing=False` để không ghi đè tệp vừa pull từ Google Drive.
  - `_load_sidecar()` / `_save_sidecar()`: Nạp/lưu atomic `mininotebook_chunks.json` bảo vệ bằng `self._lock`.
- **Callback mô hình**:
  - `_async_embed(texts: List[str])`: Tự động định tuyến sang `embed_query()` khi cờ `ContextVar` `_EMBED_IS_QUERY` bật (trong lúc `aquery`), ngược lại dùng `embed_documents()`.
  - `_llm_model_func(prompt, system_prompt, history_messages, **kwargs)`: Cầu nối gọi `LLMClient` cho LightRAG (xử lý fallback JSON rỗng khi trích xuất từ khóa gặp lỗi).
  - `_vision_model_func(prompt, ..., image_data, messages, **kwargs)`: Gọi VLM (OpenAI-compatible hoặc Gemini native) để mô tả hình ảnh/biểu đồ; tự bật `think: False` cho Ollama khi `reasoning_effort` là `off`.
  - `_ensure_backends_async()`: Lazy-init `LightRAG` (tự giới hạn `llm_model_max_async=1`, `max_parallel_insert=1` khi chạy Ollama local) và `RAGAnything`.
- **Lập chỉ mục & quản lý bài báo**:
  - `_prune_stuck_doc_status_async() -> int`: Dọn các mục `PENDING`/`PROCESSING`/`FAILED` mồ côi trong `kv_store_doc_status.json` trước khi nạp bài mới để tránh LightRAG replay dây chuyền.
  - `_content_list_to_parent_child_items(paper, content_list, chunker, max_chars)`: Chuyển kết quả HTML/MinerU thành `SectionChunk` phân cấp (kèm `image_path` và `parents_by_id`) và `tagged_items` gắn `[SOURCE_TAG: ...]`.
  - `_try_ingest_multimodal_async(paper, pdf_path)` & `_insert_chunks_lightrag_async(paper, chunks)`: Nhánh nạp đa phương thức qua RAG-Anything và nhánh fallback thuần văn bản.
  - `_index_pdf_for_paper(paper, pdf_path, preparsed_pages=None, replace_existing=False) -> int`: Giữ `_storage_io_lock` xuyên suốt quá trình ghi LightRAG, dọn ID cũ và cập nhật sidecar.
  - `ingest_topic(query, max_papers=3) -> Dict`: Tìm và nạp hàng loạt bài báo theo chủ đề.
  - `ingest_single_paper(paper, force=False) -> int`: Làm giàu trích dẫn, tải PDF và nạp 1 bài báo.
  - `ingest_local_pdf(pdf_path, title=None) -> Dict`: Nạp tệp PDF cục bộ.
  - `delete_paper(paper_id: str) -> int`: Xóa bài báo khỏi LightRAG, sidecar, Citation Graph và đĩa (giữ `_storage_io_lock`).
  - `get_stats() -> Dict[str, Any]`: Thống kê engine, mô hình và đồ thị.
- **Truy xuất & tổng hợp**:
  - `_query_raw_contexts_async(sub_queries, active_mode) -> List[str]`: Truy vấn LightRAG ở chế độ `hybrid`/`mix`/`local`/`global`/`naive` trong ngữ cảnh `_EMBED_IS_QUERY=True`.
  - `_reconstruct_passages_and_kg(question, sub_queries, raw_contexts, paper_id_filter=None)`: Khôi phục `RetrievedPassage` từ thẻ `chunk_id`, chấm điểm bằng `CrossEncoderReranker` và lọc theo bài báo.
  - `run(question, language='vi', paper_id_filter=None, mode=None, llm_client=None) -> SynthesisResponse`: Thực thi đồng bộ toàn bộ 4 bước Agentic RAG.
  - `run_stream(...) -> Iterator[Dict[str, Any]]`: Thực thi dạng streaming NDJSON (`status` → `sources` → `status` → `thinking`/`token`/`fallback` → `done`).

---

## 7. Agentic Workflow & LLM Client (`src/agent/`)

Kiến trúc tách thành 5 module:
- `src/agent/state.py`: `ResearchAgentState(TypedDict)` gồm `question`, `language`, `paper_id_filter`, `history`, `contextual_query`, `sub_queries`, `retrieved_passages`, `related_papers_from_graph`, `draft_answer`, `is_grounded`, `grounding_score`, `verification_notes`, `is_partial`, `ttft_ms`, `llm_ms`.
- `src/agent/workflow.py`: `passage_to_dict(p: RetrievedPassage) -> Dict` (trả `citation_tag`, `paper_id`, `paper_title`, `section_title`, `page_numbers`, `content`, `retrieval_score`, `rerank_score`).
- `src/agent/llm_client.py`: `_ThinkTagRouter` và `LLMClient` (streaming Gemini native & OpenAI-compatible, SSRF guard, retry 400/422 cho `reasoning_effort`/`think`/`thinkingConfig`).
- `src/agent/citations.py`: Prompt tổng hợp song ngữ (`get_synthesis_system_prompt`), phân tích/loại bỏ thẻ trích dẫn lồng nhau (`extract_citation_spans`, `extract_citation_ids`, `strip_citation_spans`, `normalize_arxiv_citation_id`) và giới hạn lịch sử hội thoại (`normalize_chat_history`).
- `src/agent/nodes.py`: `AgentNodes` (re-export tương thích ngược cho `LLMClient` và các hàm từ `citations.py`).

### `src/agent/llm_client.py`
- `class _ThinkTagRouter`: Tách luồng token trong cặp thẻ `<think>...</think>` sang kênh `"thinking"`, phần còn lại sang kênh `"token"`.
- `class LLMClient`:
  - Hỗ trợ Gemini native REST và mọi endpoint OpenAI-compatible (OpenAI, DeepSeek, Groq, OpenRouter, Ollama, Together, Mistral, Custom).
  - `_validate_base_url(raw_url: str)`: Chặn SSRF trên URL do client cung cấp (vẫn cho phép `LLM_BASE_URL` cấu hình sẵn phía server hoặc khi bật `ALLOW_PRIVATE_LLM_URLS=true`).
  - `resolve_endpoint_url(stream: bool = False) -> str`: Sinh URL đích theo provider.
  - `stream(prompt, temperature=0.2, system=None, max_tokens=None) -> Iterator[Tuple[str, str]]`: Streaming SSE theo thời gian thực; tự xử lý `think: False` + `/no_think` cho Qwen3 trên Ollama và `thinkingBudget: 0` cho Gemini (tự retry khi gặp 400/422).
  - `generate(prompt, temperature=0.2, system=None) -> Optional[str]`: Wrapper đồng bộ trả về chuỗi hoàn chỉnh.

### `src/agent/nodes.py`
- `class AgentNodes`:
  - `resolve_conversational_query(question, history)` & `format_history_block(history)`: Giải quyết đại từ/thứ tự từ lịch sử hội thoại và định dạng block lịch sử đã lọc tag trích dẫn cũ.
  - `decompose_query(state)`: Node 1 — tách câu hỏi so sánh/đa ý thành sub-queries tất định (< 1 ms).
  - `build_synthesis_prompt(question, passages, history=None)` & `build_extractive_answer(...)`: Tạo prompt tổng hợp và câu trả lời trích xuất dự phòng.
  - `synthesize_answer(state, prompt_override=None)` & `synthesize_answer_stream(...)`: Node 3 — tổng hợp câu trả lời có trích dẫn (đồng bộ hoặc streaming).
  - `verify_grounding(state)`: Node 4 — đối chiếu thẻ trích dẫn `[paper_id: ...]` với danh sách chunk thực tế và đo tỷ lệ trùng khớp từ vựng (hỗ trợ cross-lingual VI–EN).

---

## 8. Đánh giá định lượng (`src/evaluation/eval_pipeline.py`)

- `class EvalSample(BaseModel)` & `class EvalMetrics(BaseModel)`: Mẫu kiểm thử và bộ 4 chỉ số (`context_precision`, `context_recall`, `citation_faithfulness`, `answer_relevance`).
- `build_dynamic_benchmark(store, max_samples=5) -> List[EvalSample]`: Tự sinh câu hỏi đơn bài và câu hỏi so sánh từ các bài báo đang có trong kho.
- `class RAGEvaluator`:
  - `evaluate_response(sample, response) -> EvalMetrics`: Tính toán 4 chỉ số đánh giá định lượng.
  - `run_benchmark(agent, samples, language=None, mode=None) -> Dict`: Chạy toàn bộ tập mẫu và tổng hợp điểm trung bình.
  - `run_ablation_study(engine, modes=('naive','local','global','hybrid'), samples=None) -> Dict`: So sánh song song các chế độ truy xuất LightRAG.

---

## 9. Đồng bộ Google Drive (`src/storage/drive_sync.py`)

- `class SyncTarget` & `class SyncReport`: Khai báo thư mục đồng bộ (gắn kèm `lock`) và báo cáo kết quả (`copied`, `skipped`, `deleted`, `errors`, property `ok`).
- `class DriveSync`:
  - `from_settings() -> Optional[DriveSync]`: Khởi tạo từ `DRIVE_SYNC_DIR`, trả `None` nếu tắt.
  - `register_lock(target_name: str, lock: Any)`: Gắn khóa đồng bộ (vd. `lightrag_engine._storage_io_lock`, `citation_graph._lock`) cho từng thư mục.
  - `pull(hooks=None) -> SyncReport`: Khôi phục tệp mới hơn/còn thiếu từ Drive về đĩa cục bộ bằng bản sao atomic (`.tmp` → `os.replace`), không bao giờ xóa tệp cục bộ.
  - `push(allow_delete=False) -> SyncReport`: Sao lưu thay đổi cục bộ lên Drive; chỉ xóa tệp trên Drive theo manifest nếu tiến trình hiện tại đã `pull()` thành công hoặc truyền `allow_delete=True`.
  - `schedule_push()` / `flush()` / `close()`: Cơ chế debounce tránh ghi dồn lên Google Drive FUSE.
  - `status() -> Dict[str, Any]`: Thống kê số tệp cục bộ/từ xa theo từng target.

### `src/storage/notebook_manager.py`
- `validate_notebook_id(raw_id)` & `slugify_notebook_id(title, existing_ids=None)`: Chuẩn hóa slug sổ tay an toàn (`default` hoặc `^[a-z0-9][a-z0-9_-]{0,47}$`).
- `class _NotebookSyncGuard`: Context manager re-entrant theo thread để kết hợp nhiều khóa khi `DriveSync` quét thư mục `notebooks/` và `notebooks_registry.json`.
- `class NotebookWorkspace` & `class NotebookManager`: Cô lập hoàn toàn thư mục PDF/Markdown/CitationGraph/LightRAG theo từng sổ tay trong khi dùng chung Embedder & Reranker; bảo vệ registry liên tiến trình bằng `flock` (`.notebooks_registry.lock`), xóa hai pha qua `.deleting_notebooks/` kèm `pending_cleanups` và cung cấp `notebooks_sync_lock` / `registry_sync_lock`.

---

## 10. Server Helpers (`app/`)

### `app/jobs.py`
- `class _JobPollAccessFilter(logging.Filter)`: Ẩn các dòng `200 OK` lặp lại của `GET /api/jobs/...` trên `uvicorn.access`.
- `class _BackgroundJobManager`: Hàng đợi tác vụ nền thread-safe cho `/api/ingest/async` và `/api/upload/async` (`MAX_HISTORY = 200`, `MAX_PENDING = 20`), theo dõi `track_sync_op(notebook_id)` để chặn race condition khi xóa notebook (`begin_notebook_delete` / `end_notebook_delete` theo token sở hữu) và dọn sạch khi `shutdown()`.

### `app/uploads.py`
- `_save_uploaded_pdf(file, raw_pdf_dir=None) -> tuple[Path, bool]`: Kiểm tra phần mở rộng `.pdf`, giới hạn **50 MB** (`413`), magic bytes `%PDF-`, dedup theo SHA-256 và gắn hậu tố `_hash6` khi trùng tên khác nội dung.
- `_commit_upload_ref(save_path)` & `_rollback_uploaded_pdf(save_path, _created_new=False)`: Quản lý ref-count đảm bảo không xóa nhầm tệp PDF đang được tác vụ đồng thời sử dụng khi có upload lỗi.
