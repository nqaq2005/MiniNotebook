# MiniNotebook API & CLI Reference

Tài liệu đặc tả đầy đủ cho toàn bộ REST API (`app/server.py`), giao thức NDJSON streaming, cơ chế xác thực/bảo mật và giao diện dòng lệnh (`cli.py`) của **MiniNotebook v0.20 (LightRAG + RAG-Anything Multimodal Graph-RAG)**.

## 1. Xác thực, CORS & Middleware (`app/server.py`)

| Thành phần | Mô tả |
| :--- | :--- |
| **Auth Middleware** (`_api_auth_middleware`) | Khi biến môi trường `API_AUTH_TOKEN` được đặt, mọi request tới `/api/*` (trừ `OPTIONS`) phải gửi kèm `Authorization: Bearer <token>` hoặc header `X-API-Key: <token>`. So sánh constant-time bằng `hmac.compare_digest`. Thiếu hoặc sai token trả về `401 Unauthorized`. |
| **Swagger / OpenAPI Lock** | Khi `API_AUTH_TOKEN` bật, `/docs` và `/openapi.json` tự động bị vô hiệu hóa (`None`). |
| **CORS** | Đọc từ `CORS_ALLOW_ORIGINS` (phân tách bằng dấu phẩy, mặc định `http://localhost:8000,http://127.0.0.1:8000`, `allow_credentials=False`). |
| **CSP Report-Only** | `GET /` trả kèm header `Content-Security-Policy-Report-Only` hạn chế nguồn script/style/font/img/connect và khóa `object-src 'none'`, `frame-ancestors 'none'`. |
| **Lifespan** (`lifespan`) | Khi tắt server, tự động gọi `job_manager.shutdown()`, `notebook_manager.close_all()`, `lightrag_engine.close()` và `drive_sync.flush()`/`drive_sync.close()`. |

---

## 2. REST API Endpoints

### `GET /healthz`
Kiểm tra trạng thái sống của server (dùng cho Docker `HEALTHCHECK` và Colab tunnel probe). Không yêu cầu auth.

- **Response `200 OK`**:
```json
{ "status": "ok" }
```

---

### `GET /`
Phục vụ giao diện Web UI chính (`app/index.html`).

- **Response `200 OK`**: `text/html` (`FileResponse`).
- **Errors**: `404 Not Found` nếu thiếu `app/index.html`.

---

### `GET /api/stats`
Trả về thống kê kho tài liệu, cấu hình engine/model hiện hành, danh sách bài báo đã lập chỉ mục, gợi ý câu hỏi và trạng thái `DriveSync`.

- **Response `200 OK`**:
```json
{
  "notebook": { "notebook_id": "default", "title": "Sổ tay nghiên cứu" },
  "notebooks": [
    {
      "notebook_id": "default",
      "title": "Sổ tay nghiên cứu",
      "is_default": true,
      "ingested_papers": 3,
      "indexed_chunks": 42
    }
  ],
  "metrics": {
    "ingested_papers": 3,
    "indexed_chunks": 42,
    "total_nodes": 120,
    "total_citation_edges": 117
  },
  "config": {
    "rag_engine": "lightrag",
    "embedding_backend": "fastembed",
    "reranker_backend": "fastembed",
    "lightrag_query_mode": "hybrid",
    "arxiv_prefer_html": true,
    "drive_sync_enabled": false,
    "llm_provider": "gemini",
    "llm_model": "gemini-2.5-flash",
    "llm_base_url": "",
    "llm_reasoning_effort": "off",
    "llm_language": "vi",
    "llm_configured": true,
    "embedder": "FastEmbedder",
    "embedding_model": "intfloat/multilingual-e5-large",
    "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2"
  },
  "papers": [
    {
      "paper_id": "2305.14314",
      "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
      "authors": ["Tim Dettmers"],
      "published_date": "2023-05-23",
      "citation_count": 4200,
      "out_refs": 38,
      "chunk_count": 14,
      "sections": ["Abstract", "1. Introduction", "2. Background"],
      "abstract": "..."
    }
  ],
  "suggestions": [{ "label": "...", "question": "..." }],
  "graph": { "total_nodes": 120, "total_edges": 117 },
  "drive_sync": null
}
```

---

### `POST /api/ingest`
Tìm kiếm bài báo trên ArXiv (có fallback tự động sang OpenAlex và Semantic Scholar khi gặp HTTP 429/503), tải PDF, phân tích đa phương thức (RAG-Anything/MinerU hoặc PyMuPDF4LLM), lập chỉ mục vào LightRAG + Citation Graph và kích hoạt debounced `DriveSync.schedule_push()`.

- **Request Body (`IngestRequest`)**:
  - `query` (`str`, bắt buộc): Từ khóa tìm kiếm hoặc ArXiv ID (vd. `"2305.14314"` hoặc `"3D Gaussian Splatting"`).
  - `max_papers` (`int`, mặc định `2`, giới hạn `[1, 10]`): Số bài tối đa cần nạp.
  - `llm_provider`, `llm_model`, `llm_base_url`, `api_key`, `reasoning_effort` (`Optional[str]`): Ghi đè cấu hình LLM/VLM cho tác vụ nạp này (kiểm tra SSRF trên `llm_base_url`).
- **Response `200 OK`**:
```json
{
  "papers_ingested": 2,
  "chunks_indexed": 28,
  "failed": []
}
```
- **Errors**: `400` (truy vấn rỗng), `503` (thiếu `lightrag-hku`), `500` (lỗi tải/lập chỉ mục).

---

### `POST /api/upload`
Tải lên tệp PDF cục bộ (`multipart/form-data`), kiểm tra định dạng `%PDF-` và giới hạn **50 MB**, lưu vào `data/raw_pdfs/` (tự thêm hash hậu tố nếu trùng tên nhưng khác nội dung, có rollback nếu ingest lỗi), lập chỉ mục vào LightRAG + Citation Graph và kích hoạt `DriveSync.schedule_push()`.

- **Form Fields**:
  - `file` (`UploadFile`, bắt buộc): Tệp `.pdf` hợp lệ (`<= 50 MB`, có header `%PDF-`).
  - `title` (`Optional[str]`): Tiêu đề tùy chọn (nếu bỏ trống sẽ suy luận từ dòng đầu Markdown hoặc tên tệp).
  - `llm_provider`, `llm_model`, `llm_base_url`, `api_key`, `reasoning_effort` (`Optional[str]`): Ghi đè cấu hình LLM/VLM cho tác vụ nạp này.
- **Response `200 OK`**:
```json
{
  "paper_id": "my_paper",
  "title": "My Paper Title",
  "chunks_indexed": 12
}
```
- **Errors**: `400` (không phải `.pdf`, thiếu header `%PDF-`, hoặc PDF không trích xuất được văn bản), `413` (> 50 MB), `503` (thiếu `lightrag-hku`), `500` (lỗi xử lý).

---

### `DELETE /api/papers/{paper_id:path}`
Xóa bài báo khỏi LightRAG (`adelete_by_doc_id`), chunk sidecar, Citation Graph (tự cắt các nút tham chiếu mồ côi) và dọn sạch tệp PDF/Markdown/thư mục ảnh trên đĩa; sau đó kích hoạt `DriveSync.schedule_push()`. Hỗ trợ `paper_id` chứa dấu `/` (vd. `hep-th/9901001`) nhưng chặn path traversal (`..`, `\`, ký tự null).

- **Response `200 OK`**:
```json
{ "paper_id": "2305.14314", "removed_chunks": 14 }
```
- **Errors**: `400` (`paper_id` không hợp lệ), `404` (không tìm thấy bài báo).

---

### `POST /api/sync/push`
Ép đồng bộ ngay lập tức (hủy debounce timer) toàn bộ dữ liệu cục bộ lên thư mục Google Drive (`DRIVE_SYNC_DIR`).

- **Response `200 OK`**: `{ "ok": true, "copied": 3, "skipped": 12, "deleted": 0, "errors": [] }`
- **Errors**: `400` nếu `DRIVE_SYNC_DIR` chưa bật.

---

### `POST /api/sync/pull`
Kéo các tệp mới hơn từ Google Drive về đĩa cục bộ, sau đó nạp lại `citation_graph.load()` và gọi `lightrag_engine.reload_storage()` (hủy handle LightRAG/RAG-Anything cũ trong RAM **không** ghi đè đĩa, rồi nạp lại sidecar).

- **Response `200 OK`**: `{ "ok": true, "copied": 2, "skipped": 10, "deleted": 0, "errors": [] }`
- **Errors**: `400` nếu `DRIVE_SYNC_DIR` chưa bật.

---

### `POST /api/ask`
Đặt câu hỏi nghiên cứu dạng đồng bộ (non-streaming) qua quy trình 4 bước: tách câu hỏi → truy xuất LightRAG + rerank đa phương thức → tổng hợp có trích dẫn → kiểm định tính có căn cứ (`verify_grounding`).

- **Request Body (`AskRequest`)**:
  - `question` (`str`, bắt buộc)
  - `search_mode` (`str`, mặc định `"hybrid"`): Chế độ truy xuất (`hybrid`, `mix`, `local`, `global`, `naive`).
  - `lightrag_mode` (`Optional[str]`): Nếu truyền sẽ ưu tiên hơn `search_mode`.
  - `paper_id_filter` (`Optional[str]`): Giới hạn truy xuất trong một bài báo cụ thể.
  - `notebook_id` (`Optional[str]`): Chọn sổ tay đích (ưu tiên `notebook_id` trong request body hơn header `X-Notebook-Id`, mặc định `"default"`).
  - `history` (`List[ChatTurn]`, tùy chọn): Tối đa 6 tin nhắn (~3 lượt hỏi–đáp) gần nhất để giải quyết câu hỏi nối tiếp đa lượt.
  - `llm_provider`, `llm_model`, `llm_base_url`, `api_key`, `reasoning_effort` (`Optional[str]`): Ghi đè cấu hình LLM cho từng request (kiểm tra SSRF trên `llm_base_url`).
  - `language` (`Optional[str]`, mặc định `"vi"`): `"vi"` hoặc `"en"`.
- **Response `200 OK`**:
```json
{
  "question": "...",
  "sub_queries": ["..."],
  "answer": "...",
  "is_grounded": true,
  "related_papers_from_graph": ["..."],
  "citations": [
    {
      "citation_tag": "[2305.14314: Abstract, p.1]",
      "paper_id": "2305.14314",
      "paper_title": "...",
      "section_title": "Abstract",
      "page_numbers": [1],
      "content": "...",
      "retrieval_score": 0.42,
      "rerank_score": 0.91
    }
  ]
}
```
- **Errors**: `400` (câu hỏi rỗng hoặc `llm_base_url` vi phạm SSRF), `503` (thiếu `lightrag-hku`).

---

### `POST /api/ask/stream`
Phiên bản streaming của `/api/ask`, trả về `application/x-ndjson` (mỗi dòng là một JSON object độc lập).

- **Request Body**: Giống `AskRequest`.
- **Các loại sự kiện NDJSON (`type`)**:
  1. `{"type": "status", "stage": "retrieval" | "generation", "message": "..."}` — Cập nhật trạng thái tiến trình truy xuất / chờ token đầu tiên.
  2. `{"type": "sources", "sub_queries": [...], "citations": [...], "related_papers_from_graph": [...], "retrieval_ms": 142}` — Gửi ngay sau khi hoàn tất truy xuất & rerank.
  3. `{"type": "thinking", "text": "..."}` — Luồng suy luận (nếu bật `reasoning_effort` và model xuất `<think>` hoặc `reasoning_content`).
  4. `{"type": "token", "text": "..."}` — Từng mảnh văn bản câu trả lời.
  5. `{"type": "fallback", "message": "...", "text": "..."}` — Câu trả lời trích xuất dự phòng khi LLM không cấu hình hoặc gặp lỗi.
  6. `{"type": "done", "answer": "...", "is_grounded": true, "grounding_score": 0.92, "is_partial": false, "timings": {"retrieval_ms": ..., "ttft_ms": ..., "llm_ms": ..., "total_ms": ...}}` — Kết thúc luồng kèm kết quả kiểm định grounding và chỉ số độ trễ.
  7. `{"type": "error", "message": "..."}` — Thông báo lỗi không mong muốn trong quá trình stream.

---

## 3. Giao diện dòng lệnh (`cli.py`)

Mọi lệnh (trừ `sync`) đều tự động `drive_sync.pull()` lúc mở và `drive_sync.flush()` sau các thao tác ghi nếu `DRIVE_SYNC_DIR` được cấu hình.

| Lệnh | Tham số chính | Chức năng |
| :--- | :--- | :--- |
| `python cli.py ingest` | `-q/--query` (bắt buộc), `-n/--max-papers` (mặc định `2`), `-N/--notebook` | Tìm kiếm ArXiv/OpenAlex, tải PDF và lập chỉ mục vào LightRAG. |
| `python cli.py sync-local` | `-N/--notebook` | Quét `raw_pdfs/*.pdf` của sổ tay và lập chỉ mục các PDF chưa có trong Citation Graph (bỏ qua từng file lỗi mà không dừng toàn lô). |
| `python cli.py reindex` | `-N/--notebook` | Lập lại chỉ mục cho toàn bộ PDF và bài ArXiv HTML trong sổ tay (chịu lỗi theo từng tệp, giữ `Abstract` và rollback khi lỗi lưu đồ thị). |
| `python cli.py ask` | `-q/--question`, `--mode` (`hybrid\|mix\|local\|global\|naive`), `--provider`, `--base-url`, `--model`, `--reasoning-effort`, `--language` (`vi\|en`), `-N/--notebook` | Truy vấn LightRAG và in sub-queries, câu trả lời tổng hợp cùng trạng thái grounding. |
| `python cli.py stats` | `-N/--notebook` | In JSON thống kê LightRAG, embedder, reranker và Citation Graph. |
| `python cli.py eval` | `-N/--notebook` | Tạo benchmark động từ các bài báo hiện có và chạy ablation study so sánh các chế độ truy xuất LightRAG (`naive`, `local`, `global`, `hybrid`). |
| `python cli.py notebooks <list\|create\|rename\|delete>` | `--title/-t`, `--id` | Quản lý các sổ tay nghiên cứu cô lập (`default` và các sổ tay phụ trong `data/notebooks/<slug>/`). |
| `python cli.py sync <action>` | `pull \| push \| status`, `--allow-delete` (cho `push`) | Đồng bộ thủ công hoặc xem trạng thái `DriveSync`. |

### Multi-Notebook Workspace Endpoints (v16)

Mọi endpoint `/api/stats`, `/api/ingest(/async)`, `/api/upload(/async)`, `/api/papers/{id}`, `/api/ask(/stream)` đều hỗ trợ header `X-Notebook-Id: <notebook_id>` (mặc định `"default"`).

| Method & Path | Status | Description |
| :--- | :--- | :--- |
| `GET /api/notebooks` | `200 OK` | Liệt kê toàn bộ sổ tay cùng số bài báo & phân đoạn. |
| `POST /api/notebooks` | `201 Created` | Tạo sổ tay mới (`{title, notebook_id?}`). |
| `PATCH /api/notebooks/{id}` | `200 OK` | Đổi tên sổ tay (`{title}`). |
| `DELETE /api/notebooks/{id}` | `200 OK` / `400` | Xóa sổ tay phụ và dữ liệu bên trong (chặn xóa `"default"`). |

| Method & Path | Status | Description |
| :--- | :--- | :--- |
| `POST /api/ingest/async` | `202 Accepted` | Enqueue ArXiv topic/ID ingestion (`IngestRequest`) in background; returns `{job_id, status, stage, ...}`. |
| `POST /api/upload/async` | `202 Accepted` | Validate & enqueue local PDF upload (`multipart/form-data`) in background; returns `{job_id, status, stage, ...}`. |
| `GET /api/jobs/{job_id}` | `200 OK` / `404` | Poll job state (`queued` / `running` / `completed` / `failed`), `elapsed_seconds`, `result`, or `error` & `status_code`. |
| `GET /api/jobs` | `200 OK` | List up to 50 recent background jobs (newest first). |
