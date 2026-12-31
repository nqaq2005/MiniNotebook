<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/branding/logo-dark.svg" />
    <img src="docs/branding/logo.svg" alt="MiniNotebook" width="420" />
  </picture>
</p>

Ứng dụng **Graph RAG cá nhân** xây dựng trên **LightRAG (`lightrag-hku==1.5.8`)**, **Gemini API (`google-genai`)**, **FastAPI** và **SQLite** — chạy trực tiếp trên máy cá nhân tại `http://127.0.0.1:8000`.

Xem đặc tả kiến trúc đầy đủ tại [docs/ARCHITECTURE_V2_SPEC.md](docs/ARCHITECTURE_V2_SPEC.md).

## Tính năng chính

- **Nạp tài liệu theo mục (`.pdf`, `.md`, `.txt`, ≤ 50 MB/tệp)**:
  - Hỗ trợ PDF có lớp chữ (tự từ chối PDF scan nếu trung bình `< 50` ký tự/trang).
  - Chuẩn hóa **NFC**, tách mục tôn trọng code fence, lặp header bảng dài và gắn **Contextual Prefix** `[Doc: ... | Section: ... | p.X]`.
  - Chống trùng **SHA-256** (`200 skipped`), chặn trùng tên tệp (`409` — xóa bản cũ trước khi nạp lại), tự rollback bản dở trong LightRAG khi gặp lỗi.
- **Đồ thị tri thức + Vector theo từng notebook**:
  - Mỗi notebook tương ứng một workspace độc lập tại `data/lightrag/<notebook_id>/`.
  - Chỉ `src/mininotebook/rag/engine.py` import `lightrag`.
- **So sánh trực tiếp `mix` vs `naive`**:
  - `mix` (mặc định): truy xuất đồ thị tri thức (thực thể + quan hệ) kết hợp vector.
  - `naive`: chỉ vector để làm mốc đối chiếu.
- **Hỏi đáp SSE có trích dẫn & kiểm soát ảo giác**:
  - Tự viết lại câu hỏi độc lập theo lịch sử chat (`HISTORY_TURNS`).
  - Trả lời theo luồng SSE (`status`, `sources`, `token`, `done`, `error`) kèm thẻ `[S1]`, `[S2]` trỏ đúng tệp gốc, mục và trang.
  - Hiện danh sách **thực thể** và **quan hệ** đã dùng trong panel bên phải.
  - Từ chối ngay khi notebook rỗng, không có chunk phù hợp hoặc LLM trả `NOT_FOUND` (giữ bộ đệm đầu luồng để không lộ token).

## Kiến trúc hệ thống

![MiniNotebook — System Architecture](docs/diagrams/system_architecture.svg)

Chiều phụ thuộc: `api/` → `rag/` → `ingestion/`, `models/`, `storage/`. Ba gói dưới chỉ phụ thuộc `config.py` và `schemas.py`; `api/` chỉ **đọc** thẳng `storage/` cho thao tác liệt kê đơn giản, mọi thao tác **ghi** đi qua `rag/`.

## Cài đặt và khởi chạy local

**Yêu cầu:** Python 3.13+ và API key Google AI Studio (`GEMINI_API_KEY`).

```bash
# 1. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# 2. Cài đặt phụ thuộc
pip install -r requirements.txt
pip install -e ".[dev]"

# 3. Tạo tệp cấu hình từ mẫu và điền GEMINI_API_KEY
cp .env.example .env
```

> **Lưu ý:**
> - **Quyền riêng tư:** Gói miễn phí của Google AI Studio có thể sử dụng dữ liệu để cải thiện sản phẩm. Không nạp tài liệu nhạy cảm bằng API key miễn phí.
> - **Chi phí & hạn mức:** Nạp tài liệu gọi LLM cho từng chunk; mỗi câu hỏi `mix` gọi LLM tách từ khóa trước khi trả lời. Giá trị mặc định `LLM_MAX_ASYNC=1`, `ENTITY_EXTRACT_MAX_GLEANING=0` giúp hạn chế lỗi `429`.

### Chạy thử nhanh qua CLI (`try.py`)

```bash
python try.py --reset
# Tùy chọn đổi model chat nếu model mặc định tạm quá tải:
python try.py --chat-model gemini-3.5-flash-lite
```

### Khởi chạy Web UI (1 tiến trình)

```bash
uvicorn mininotebook.api.server:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại <http://127.0.0.1:8000> (tài liệu OpenAPI: <http://127.0.0.1:8000/docs>).

## API chính

| Endpoint | Chức năng |
| :--- | :--- |
| `GET /healthz` | Trạng thái server và tên model đang cấu hình (không lộ API key) |
| `GET /api/notebooks` | Liệt kê notebook kèm số lượng tài liệu |
| `POST /api/notebooks` | Tạo notebook mới (tự sinh slug từ tên tiếng Việt nếu bỏ trống `notebook_id`) |
| `DELETE /api/notebooks/{id}` | Xóa notebook, workspace LightRAG, tệp uploads và cascade SQLite |
| `GET /api/notebooks/{id}/documents` | Liệt kê tài liệu trong notebook |
| `POST /api/notebooks/{id}/documents` | Upload đồng bộ (`201` mới, `200 skipped` trùng SHA-256, `409` trùng tên, `400`/`413` lỗi đầu vào) |
| `DELETE /api/notebooks/{id}/documents/{doc_id}` | Xóa khỏi LightRAG trước rồi mới xóa SQLite và tệp vật lý |
| `POST /api/notebooks/{id}/ask/stream` | `{question, mode?}` — SSE `status`, `sources`, `token`, `done`, `error` |
| `GET /api/notebooks/{id}/history` | Lấy lịch sử hội thoại của notebook |
| `DELETE /api/notebooks/{id}/history` | Xóa lịch sử hội thoại của notebook |

## Cấu trúc thư mục

```text
MiniNotebook/
├── pyproject.toml / requirements.txt / .env.example
├── try.py                          # Thử nghiệm đầu-cuối, so naive với mix
├── docs/
│   ├── ARCHITECTURE_V2_SPEC.md
│   └── diagrams/
├── src/mininotebook/
│   ├── config.py                   # Settings (Pydantic BaseSettings)
│   ├── schemas.py                  # Schema dữ liệu & chuẩn hóa NFC
│   ├── ingestion/                  # Markdown/TXT, PDF (PyMuPDF4LLM), SectionAwareChunker
│   ├── models/                     # Gemini LLM & Embedding (không dùng gemini_embed sẵn)
│   ├── storage/                    # SQLite (aiosqlite): notebooks, documents, chat_turns
│   ├── rag/                        # engine.py (duy nhất import lightrag), ingest, query, citations
│   └── api/                        # FastAPI server & REST/SSE routes
├── web/                            # Giao diện tĩnh HTML/CSS/ES Modules thuần (không CDN)
├── tests/                          # Unit & API tests chạy hoàn toàn offline
└── data/                           # Tự tạo, không commit (app.db, tmp/, uploads/, lightrag/)
```

## Kiểm thử

Toàn bộ bộ kiểm thử chạy **100% offline** bằng model và tokenizer giả:

```bash
# Python unit & API tests
pytest -v

# Lint Python
ruff check src tests try.py

# Kiểm tra cú pháp JavaScript ES Modules
node --check web/static/js/api.js web/static/js/documents.js web/static/js/chat.js web/static/js/app.js
```

## Giấy phép

Phát hành theo [MIT License](LICENSE).
