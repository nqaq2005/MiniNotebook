# MiniNotebook v2 — Đặc Tả Kiến Trúc (Graph RAG với LightRAG)

## 1. Tổng quan

**MiniNotebook v2** là dự án cá nhân để làm **Graph RAG**: nạp tài liệu, dựng đồ thị tri thức bằng **LightRAG**, hỏi đáp kèm trích dẫn, quản lý theo notebook.

### 1.1. Trong phạm vi

1. Nạp `.pdf` (có lớp chữ) và `.md`/`.txt` (≤ 50 MB/tệp).
2. LightRAG trích thực thể, quan hệ và lập chỉ mục đồ thị + vector.
3. Truy xuất hai chế độ: `mix` (đồ thị + vector, mặc định) và `naive` (chỉ vector, làm mốc so sánh).
4. Trả lời có trích dẫn `[S1]`, `[S2]`; nói rõ khi tài liệu không có thông tin.
5. Tạo/xóa notebook, tải lên/xóa tài liệu (muốn cập nhật tệp thì xóa bản cũ rồi tải lên lại), lịch sử chat.

### 1.2. Nguyên tắc

- **Không viết lại thứ LightRAG đã có:** không tự làm vector index, BM25 hay RRF.
- **Một lớp bọc duy nhất:** chỉ `rag/engine.py` được import `lightrag`.
- **Cloud trước:** Gemini API (key Google AI Studio). Local (Ollama) để sau.
- **Một tiến trình:** `uvicorn` 1 worker.

### 1.3. Yêu cầu khác

- **1 người dùng local:** chạy trực tiếp bằng `.venv` tại `127.0.0.1:8000` (không Docker, không cần xác thực token).
- **Quyền riêng tư:** gói miễn phí của Google AI Studio dùng dữ liệu để cải thiện sản phẩm ([bảng giá](https://aistudio.google.com/docs/pricing)). Không nạp tài liệu nhạy cảm bằng key miễn phí.
- **Chi phí:** nạp tài liệu gọi LLM cho từng chunk; mỗi câu hỏi `mix` gọi LLM để tách từ khóa rồi mới sinh câu trả lời. Đo hạn mức trước khi nạp nhiều.

## 2. Kiến trúc

![MiniNotebook v2 — System Architecture](diagrams/system_architecture.svg)

|Tầng|Thành phần|Trách nhiệm|
|:--|:--|:--|
|Client|`web/`|REST + SSE qua `fetch`, escape nội dung|
|API|`api/`|Routing, upload, SSE|
|Nghiệp vụ|`rag/`|Nạp, truy vấn, trích dẫn, bọc LightRAG|
|Parsing|`ingestion/`|Tệp → chunk theo mục|
|Model|`models/`|Hàm LLM và embedding Gemini đưa vào LightRAG|
|Lưu trữ app|`storage/`|SQLite: notebook, tài liệu, lịch sử|
|Lưu trữ tri thức|LightRAG|`data/lightrag/<notebook_id>/`|

## 3. Pipeline

### 3.1. Nạp tài liệu

```mermaid
flowchart TD
    A["Upload → data/tmp/ + SHA-256"] --> B{"Trùng SHA-256 trong notebook?"}
    B -- "Có" --> B1["Bỏ qua, trả doc_id cũ (200 skipped)"]
    B -- "Không" --> B2{"Trùng filename?"}
    B2 -- "Có" --> B3["Trả 409 — xóa bản cũ trước"]
    B2 -- "Không" --> C["Parser (.pdf / .md / .txt) → CanonicalDocument (NFC)"]
    C --> D["SectionAwareChunker + Contextual Prefix"]
    D --> E["LightRAG ainsert (split_by_character: <<<CHUNK>>>)"]
    E --> F{"doc_status = processed?"}
    F -- "Không" --> X["adelete_by_doc_id bản dở + xóa tệp tạm; báo lỗi"]
    F -- "Có" --> G["Lưu data/uploads/ + ghi SQLite documents (201)"]
```

### 3.2. Hỏi đáp

```mermaid
flowchart TD
    Q["Câu hỏi + notebook_id + mode"] --> E{"Notebook có tài liệu?"}
    E -- "Không" --> A0["Từ chối, không gọi LLM"]
    E -- "Có" --> R["Có lịch sử: viết lại thành câu độc lập"]
    R --> S["LightRAG aquery_data → entities, relationships, chunks"]
    S --> T{"Có chunk?"}
    T -- "Không" --> A1["Từ chối, không gọi LLM"]
    T -- "Có" --> U["Gemini SSE: trả lời kèm [S#] hoặc NOT_FOUND"]
    U --> N{"Trả về NOT_FOUND?"}
    N -- "Có" --> A2["Từ chối (abstained = true); lưu chat_turns"]
    N -- "Không" --> V["Đối chiếu trích dẫn [S#]; lưu chat_turns"]
```

## 4. Cấu trúc thư mục

Số trong ngoặc vuông là chặng tạo tệp.

```text
MiniNotebook/
│
├── pyproject.toml                  [1]
├── requirements.txt                [1]  Pin lightrag-hku==1.5.8
├── .env.example                    [1]
├── .gitignore                      [1]  Chặn .env và data/
├── README.md                       [3]
├── try.py                          [1]  Nạp + hỏi thử, so naive với mix
│
├── docs/
│   ├── ARCHITECTURE_V2_SPEC.md
│   └── diagrams/
│       ├── system_architecture.svg
│       └── system_architecture.excalidraw
│
├── src/
│   └── mininotebook/
│       ├── __init__.py             [1]
│       ├── config.py               [1]
│       ├── schemas.py              [1]
│       │
│       ├── ingestion/
│       │   ├── __init__.py         [1]
│       │   ├── base.py             [1]  BaseParser + ParserRegistry
│       │   ├── pdf_parser.py       [1]
│       │   ├── markdown_parser.py  [1]
│       │   └── chunker.py          [1]
│       │
│       ├── models/
│       │   ├── __init__.py         [1]
│       │   ├── llm.py              [1]  Hàm LLM Gemini + retry
│       │   └── embeddings.py       [1]  Hàm embedding Gemini
│       │
│       ├── storage/
│       │   ├── __init__.py         [2]
│       │   ├── database.py         [2]
│       │   └── repositories.py     [2]
│       │
│       ├── rag/
│       │   ├── __init__.py         [1]
│       │   ├── engine.py           [1]  Bọc LightRAG
│       │   ├── query_service.py    [1]
│       │   ├── citations.py        [1]
│       │   ├── prompts.py          [1]
│       │   └── ingest_service.py   [2]  Chống trùng, xóa, dọn lỗi
│       │
│       └── api/
│           ├── __init__.py         [3]
│           ├── server.py           [3]
│           ├── routes_notebooks.py [3]
│           ├── routes_documents.py [3]
│           └── routes_chat.py      [3]
│
├── web/
│   ├── index.html                  [3]
│   └── static/
│       ├── css/
│       │   └── styles.css          [3]
│       └── js/
│           ├── api.js              [3]
│           ├── app.js              [3]
│           ├── documents.js        [3]
│           └── chat.js             [3]
│
├── tests/
│   ├── fixtures/                   [1]
│   ├── test_parsers.py             [1]
│   ├── test_chunker.py             [1]
│   ├── test_engine.py              [2]  LightRAG với model/tokenizer giả
│   ├── test_ingest_service.py      [2]
│   ├── test_query_service.py       [2]
│   └── test_api.py                 [3]
│
└── data/                                Tự tạo, không commit
    ├── app.db
    ├── tmp/                             Xóa sạch khi khởi động
    ├── uploads/<notebook_id>/<doc_id>.<ext>
    └── lightrag/<notebook_id>/          Đồ thị, vector, KV, cache LLM
```

**Chiều phụ thuộc:** `api/` → `rag/` → `ingestion/`, `models/`, `storage/`. Ba gói dưới chỉ phụ thuộc `config.py`, `schemas.py`. `api/` được **đọc** thẳng `storage/` cho thao tác đơn giản (notebooks, history); mọi thao tác **ghi** tài liệu và notebook đi qua `rag/`.

## 5. Đặc tả module

### 5.1. Cấu hình (`.env`)

```env
GEMINI_API_KEY=
EXTRACT_LLM_MODEL=gemini-3.5-flash-lite
CHAT_LLM_MODEL=gemini-3.8-flash
EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_DIM=768
QUERY_MODE=mix
COSINE_THRESHOLD=0.2
SUMMARY_LANGUAGE=Vietnamese
ENTITY_EXTRACT_MAX_GLEANING=0
LLM_MAX_ASYNC=1
EMBEDDING_MAX_ASYNC=2
CHUNK_MAX_CHARS=1000
CHUNK_OVERLAP_CHARS=150
CHUNK_MIN_CHARS=150
HISTORY_TURNS=4
MAX_UPLOAD_MB=50
HOST=127.0.0.1
PORT=8000
DATA_DIR=./data
```

Tên model LLM là lựa chọn khởi đầu; đổi nếu chất lượng trích xuất tiếng Việt chưa đạt.

- `config.py` đặt `SettingsConfigDict(..., extra="ignore")` để không lỗi nếu còn biến môi trường lạ.
- Đây là cấu hình của app: `engine.py` phải **truyền tường minh** vào `LightRAG(...)` (xem 5.4).
- `GLEANING=0` để tiết kiệm lượt gọi khi thử nghiệm (mặc định của LightRAG là 1); nâng lên 1 nếu thấy sót thực thể.
- `*_MAX_ASYNC` đặt thấp để đỡ dính `429` ở gói miễn phí; tăng theo hạn mức thực tế (mặc định của LightRAG là 4 và 8).

### 5.2. `ingestion/`

- PDF: PyMuPDF4LLM theo trang; trung bình `< 50` ký tự/trang thì báo lỗi PDF scan.
- Markdown: tôn trọng code fence; `.txt` là một mục.
- Mọi văn bản và câu hỏi chuẩn hóa **NFC**; loại chuỗi `<<<CHUNK>>>` nếu có trong văn bản gốc.
- `SectionAwareChunker`: cắt theo mục, `≤ 1000` ký tự, overlap 150 trong cùng mục, bảng dài lặp header. Mỗi chunk mở đầu bằng `[Doc: <Title> | Section: <H1 > H2> | p.X]`.
- **Cắt cứng dự phòng:** đoạn, hàng bảng hoặc khối code đơn lẻ vượt giới hạn thì cắt theo ký tự, không để chunk nào quá cỡ.

### 5.3. `models/`

- `llm.py`: hàm async `(prompt, system_prompt=None, history_messages=[], **kwargs) -> str`, retry `429/503` theo backoff. Model trích xuất nên tắt chế độ suy luận ([khuyến nghị của LightRAG](https://github.com/HKUDS/LightRAG)).
- `embeddings.py`: **tự viết, không dùng `gemini_embed` có sẵn.** Ở bản 1.5.8, hàm đó truyền `task_type` và một `list[str]`, trong khi `gemini-embedding-2` [không nhận `task_type`](https://ai.google.dev/gemini-api/docs/embeddings.md.txt) và cần mỗi đoạn bọc trong một `Content`.
    - Khai báo `EmbeddingFunc(embedding_dim=..., func=embed, model_name=EMBEDDING_MODEL, max_token_size=8192, supports_asymmetric=True)`.
    - Chữ ký `embed(texts, context="document")`; truyền `output_dimensionality=EMBEDDING_DIM`; retry `429/503` như `llm.py`.
    - `document`: `title: none | text: {t}`; `query`: `task: search result | query: {t}`.
    - Kiểm tra số vector bằng số đoạn; chỉ chia chuẩn L2 khi norm `> 0`.

### 5.4. `rag/engine.py`

- Mỗi notebook một instance `LightRAG(working_dir=data/lightrag, workspace=notebook_id)`, tạo khi cần và giữ trong RAM.
- Tham số bắt buộc truyền khi tạo:
    
    ```python
    addon_params={"language": settings.summary_language},
    entity_extract_max_gleaning=settings.entity_extract_max_gleaning,
    llm_model_max_async=settings.llm_max_async,
    embedding_func_max_async=settings.embedding_max_async,
    cosine_better_than_threshold=settings.cosine_threshold,
    ```
    
    Không truyền ngôn ngữ thì LightRAG dùng **English** cho tên, mô tả thực thể.
    
- `llm_model_func` dùng `EXTRACT_LLM_MODEL` cho cả trích xuất lẫn tách từ khóa. Muốn tách riêng thì dùng `role_llm_configs`.
- Factory của engine nhận tùy chọn `tokenizer` để unit test (`test_engine.py`) truyền tokenizer giả, chạy offline không cần tải cache `tiktoken` từ mạng.
- Gọi `initialize_storages()` sau khi tạo, `finalize_storages()` khi tắt.
- **Giữ cách chunk của mình:** dùng cơ chế cắt sẵn của LightRAG 1.5.8 — nối các chunk bằng `"\n<<<CHUNK>>>\n"` rồi gọi `ainsert(joined_text, split_by_character="\n<<<CHUNK>>>\n", split_by_character_only=False, ids=doc_id, file_paths="<doc_id>.<ext>")`. LightRAG sẽ tự cắt phụ nếu một chunk vượt giới hạn token.
    - `file_paths` phải **duy nhất**: thử nghiệm cho thấy tài liệu thứ hai trùng tên tệp bị bỏ qua, không báo lỗi.
    - `ainsert` **không ném lỗi** khi embedding hỏng: phải đọc `aget_docs_by_ids` và kiểm tra `processed`.
- Truy xuất: `aquery_data(q, QueryParam(mode=..., enable_rerank=False))`.
- Xóa: `adelete_by_doc_id(doc_id)`; có thể gọi LLM để dựng lại thực thể dùng chung, nên chậm và có thể lỗi.
- Xóa notebook: `finalize_storages()`, gỡ instance khỏi RAM, xóa `data/lightrag/<notebook_id>/` và gỡ `<notebook_id>` khỏi danh sách `members` trong `data/lightrag/config_storage_anchor.json` (giữ nguyên tệp anchor và `storage_uuid` của các notebook còn lại).
- **Đổi model/chiều embedding:** dự án cá nhân không khóa phiên bản vector; nếu đổi `EMBEDDING_MODEL` hoặc `EMBEDDING_DIM` thì tạo notebook mới hoặc nạp lại tài liệu.

### 5.5. `storage/` (SQLite `data/app.db`)

|Bảng|Cột chính|
|:--|:--|
|`notebooks`|`notebook_id` (regex `^[a-z0-9][a-z0-9_-]{0,63}$`), `name`, `created_at`|
|`documents`|`doc_id`, `notebook_id`, `filename`, `sha256`, `page_count`, `chunk_count`, `created_at`; `UNIQUE(notebook_id, sha256)`, `UNIQUE(notebook_id, filename)`|
|`chat_turns`|`turn_id`, `notebook_id`, `question`, `rewritten_question`, `answer`, `mode`, `citations_json` (nguồn đã trích dẫn), `sources_json` (toàn bộ đoạn nguồn truy xuất kèm nội dung), `graph_json` (thực thể, quan hệ đã dùng), `abstained`, `created_at`|

`documents` chỉ chứa tài liệu đã nạp thành công.

### 5.6. `rag/ingest_service.py`

- Một khóa ghi `asyncio.Lock` chung cho các thao tác nạp/xóa (upload chờ khóa trực tiếp; `DELETE` có thể chờ hoặc trả `409` khi đang nạp).
- **Upload đồng bộ:**
  1. Lưu tệp vào `data/tmp/` và tính SHA-256.
  2. Trùng `sha256` trong notebook → xóa tệp tạm, trả `doc_id` cũ (`200 skipped`).
  3. Trùng `filename` trong notebook → xóa tệp tạm, trả `409` (muốn cập nhật thì xóa bản cũ trước rồi tải lên lại).
  4. Parse → chunk → `ainsert` → kiểm tra `processed` qua `aget_docs_by_ids`.
  5. Thành công → chuyển tệp sang `data/uploads/<notebook_id>/<doc_id>.<ext>`, ghi bảng `documents`, trả `201`.
- **Xóa tài liệu:** `adelete_by_doc_id` thành công trước, rồi mới xóa bản ghi SQLite và tệp.
- **Xóa notebook:** xóa theo 5.4, xóa `data/uploads/<notebook_id>/` và bản ghi SQLite.
- **Lỗi nạp:** gọi `adelete_by_doc_id` để dọn bản dở trong LightRAG và xóa tệp tạm.
- Khi khởi động server: xóa sạch `data/tmp/`.

### 5.7. `rag/query_service.py`

1. Notebook rỗng → từ chối ngay.
2. Có lịch sử → viết lại câu hỏi bằng `EXTRACT_LLM_MODEL` (nhanh, rẻ, tắt suy luận).
3. `aquery_data` theo `mode`.
4. **Không có chunk** → từ chối. Kết quả không kèm điểm số; `COSINE_THRESHOLD` là nút chỉnh độ chặt.
5. Prompt gồm entities, relationships (ngữ cảnh) và chunks đánh nhãn `[S#]` (nguồn được trích dẫn). Model được yêu cầu trả lời `NOT_FOUND` nếu nguồn không đủ → `abstained = true`. Giữ lại phần đầu luồng để nhận ra `NOT_FOUND` trước khi gửi ra UI; bỏ khoảng trắng, xuống dòng, dấu nháy, backtick và dấu chấm trước khi so.
6. Trích dẫn: tên tệp lấy qua hàm `resolve(file_path)` truyền vào từ ngoài. Chặng 1 chưa có SQLite nên dùng tiêu đề trong Contextual Prefix, không có thì dùng `file_path`; từ chặng 2 tra bảng `documents`. Mục và trang đọc từ Contextual Prefix.

## 6. API

|Endpoint|Chức năng|
|:--|:--|
|`GET/POST /api/notebooks`, `DELETE /api/notebooks/{id}`|Liệt kê, tạo, xóa|
|`POST/GET /api/notebooks/{id}/documents`, `DELETE .../{doc_id}`|Upload đồng bộ (`201`, `200 skipped` nếu trùng SHA-256, `409` nếu trùng tên tệp), liệt kê, xóa|
|`POST /api/notebooks/{id}/ask/stream`|`{question, mode?}`; SSE `status`, `sources`, `token`, `done`, `error`|
|`GET/DELETE /api/notebooks/{id}/history`|Lịch sử|
|`GET /healthz`|Tình trạng|

## 7. Lộ trình

1. **Chặng 1 — Thử LightRAG đầu-cuối (`try.py`):** parser MD/PDF, chunker, `models/`, `engine.py`, `query_service.py`, `try.py`, unit test parser & chunker. _Xong khi:_ nạp 2–3 tài liệu thật bằng Gemini, chạy 5–8 câu hỏi ở cả `naive` và `mix`, kiểm tra chất lượng tiếng Việt, trích dẫn `[S#]` và thời gian nạp.
2. **Chặng 2 — SQLite & Quản lý tài liệu:** `storage/` (3 bảng), `ingest_service.py` (chống trùng, xóa, dọn lỗi), lịch sử chat, unit test engine/ingest/query với model và tokenizer giả.
3. **Chặng 3 — FastAPI & Web UI local:** `api/`, `web/` (chạy tại `127.0.0.1:8000`, chọn `naive`/`mix`, hiện trích dẫn + thực thể/quan hệ đã dùng), `test_api.py`, cập nhật `README.md`.

## 8. Để sau

|Tính năng|Khi nào thêm|
|:--|:--|
|Parser DOCX/HTML|Khi cần nạp tài liệu ngoài PDF và MD/TXT|
|Hàng đợi job nền + thay thế tệp trực tiếp|Khi nạp tệp lớn khiến HTTP upload quá chậm hoặc hay cập nhật tệp|
|Bộ eval tự động (`golden_eval.jsonl` + `run_eval.py`)|Khi cần đo định lượng `naive` vs `mix` lặp lại|
|Docker + `API_AUTH_TOKEN` + kiểm tra/migrate `embedding_signature`|Khi cần triển khai ra ngoài máy cá nhân|
|BM25 / tìm khớp chính xác|Thử thực tế cho thấy câu hỏi theo mã hay trượt|
|Reranker (`rerank_model_func`)|Đoạn đúng được tìm thấy nhưng xếp thấp|
|Lọc theo tài liệu (`doc_ids`)|LightRAG hỗ trợ ở chế độ cần dùng|
|Hình xem đồ thị tri thức trên UI|Sau chặng 3|
|Ollama local|Bản cloud chạy ổn định|
|PostgreSQL/Neo4j|Lưu trữ tệp mặc định không còn đủ|
|OCR, XLSX, CLI|Có nhu cầu thực tế|
