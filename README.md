<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/branding/logo-dark.svg" />
    <img src="docs/branding/logo.svg" alt="MiniNotebook" width="420" />
  </picture>
</p>

<p align="center">
  <strong>Graph RAG cá nhân với LightRAG, Gemini API, FastAPI và SQLite — chạy gọn trên máy local, Docker hoặc Google Colab.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LightRAG-Graph--RAG-6D28D9?style=for-the-badge" alt="LightRAG" />
  <img src="https://img.shields.io/badge/Gemini-API-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini API" />
  <img src="https://img.shields.io/badge/SQLite-Local-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <a href="https://colab.research.google.com/github/nqaq2005/MiniNotebook/blob/main/notebooks/MiniNotebook_Colab.ipynb">
    <img src="https://img.shields.io/badge/Colab-Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License: MIT" />
  </a>
</p>

<p align="center">
  <a href="#tính-năng-chính">Tính năng</a> ·
  <a href="#bắt-đầu-nhanh">Bắt đầu nhanh</a> ·
  <a href="#kiến-trúc">Kiến trúc</a> ·
  <a href="#api-chính">API</a> ·
  <a href="#phát-triển--kiểm-thử">Phát triển</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/ui-dark.png" />
    <img src="docs/screenshots/ui-light.png" alt="Giao diện MiniNotebook — Hỏi đáp có trích dẫn nguồn" width="100%" />
  </picture>
</p>

<details>
  <summary>Xem thêm: Khám phá Đồ thị tri thức (Knowledge Graph)</summary>
  <br />
  <p align="center">
    <img src="docs/screenshots/ui-graph.png" alt="Đồ thị tri thức LightRAG trên MiniNotebook" width="100%" />
  </p>
</details>

## Tính năng chính

- **Nạp tài liệu theo mục (`.pdf` có lớp chữ, `.md`, `.txt`, ≤ 50 MB):** chuẩn hóa NFC, chunk theo mục kèm ngữ cảnh (`Contextual Prefix`), chống trùng SHA-256 và tự rollback khi lỗi.
- **Cô lập dữ liệu theo notebook:** mỗi notebook có workspace LightRAG (đồ thị + vector) và bản ghi SQLite riêng; duyệt đồ thị thực thể/quan hệ ngay sau khi nạp.
- **So sánh chế độ truy xuất:** chuyển đổi trực tiếp giữa `mix` (Đồ thị + Vector) và `naive` (chỉ Vector).
- **Hỏi đáp SSE kiểm soát ảo giác:** tự viết lại câu hỏi theo ngữ cảnh, trích dẫn `[S#]` trỏ đúng tệp/mục/trang và từ chối ngay khi nguồn không đủ (`NOT_FOUND`).
- **Web UI tĩnh tối giản (không CDN):** giao diện sáng/tối, chọn model trả lời và nhập/ghi đè `GEMINI_API_KEY` trực tiếp cho phiên chạy.

## Bắt đầu nhanh

### Google Colab (CPU miễn phí)

Mở [notebooks/MiniNotebook_Colab.ipynb](notebooks/MiniNotebook_Colab.ipynb) — notebook tự clone repo từ nhánh `main`, cài phụ thuộc và chạy `uvicorn` trực tiếp trong Colab. Đặt `GEMINI_API_KEY` qua **Colab Secrets** hoặc nhập ngay trên Web UI.

### Docker Compose

```bash
cp .env.example .env          # tùy chọn; có thể bỏ qua và nhập API key trên UI
docker compose up -d --build  # mặc định bind tại http://127.0.0.1:8000
```

Dữ liệu runtime (SQLite, uploads, đồ thị LightRAG) lưu bền vững trong volume `mininotebook_data` (`/app/data`).

### Python cục bộ (3.13+)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
cp .env.example .env          # điền GEMINI_API_KEY (hoặc nhập trên UI)
uvicorn mininotebook.api.server:app --host 127.0.0.1 --port 8000
```

Truy cập Web UI tại <http://127.0.0.1:8000> · OpenAPI tại <http://127.0.0.1:8000/docs>.

> [!NOTE]
> Tham khảo toàn bộ biến cấu hình trong [.env.example](.env.example). Gói miễn phí Google AI Studio có thể sử dụng dữ liệu để cải thiện dịch vụ — không nạp tài liệu nhạy cảm; mặc định `LLM_MAX_ASYNC=1` và `ENTITY_EXTRACT_MAX_GLEANING=0` giúp hạn chế lỗi `429`.

## Kiến trúc

![MiniNotebook — System Architecture](docs/diagrams/system_architecture.svg)

Chiều phụ thuộc: `api/` → `rag/` → `ingestion/`, `models/`, `storage/`. Duy nhất `src/mininotebook/rag/engine.py` import `lightrag`. Xem đặc tả chi tiết tại [docs/ARCHITECTURE_V2_SPEC.md](docs/ARCHITECTURE_V2_SPEC.md).

## API chính

| Endpoint | Mô tả |
| :--- | :--- |
| `GET /healthz` | Trạng thái server, model và nguồn API key (không lộ khóa gốc) |
| `GET / PUT / DELETE /api/settings/api-key` | Xem, ghi đè tạm trong RAM hoặc khôi phục `GEMINI_API_KEY` từ `.env` |
| `GET / POST / DELETE /api/notebooks` | Liệt kê, tạo (tự sinh slug tiếng Việt) và xóa notebook (`/{id}`) |
| `GET /api/notebooks/{id}/graph` | Lấy đồ thị thực thể & quan hệ toàn notebook |
| `GET / POST / DELETE /api/notebooks/{id}/documents` | Liệt kê, upload đồng bộ (`201` / `200 skipped` / `409`) và xóa tài liệu (`/{doc_id}`) |
| `POST /api/notebooks/{id}/ask/stream` | Hỏi đáp qua SSE (`status`, `sources`, `token`, `done`, `error`) |
| `GET / DELETE /api/notebooks/{id}/history` | Đọc và xóa lịch sử hội thoại |

## Phát triển & Kiểm thử

Toàn bộ bộ test chạy **100% offline** bằng model và tokenizer giả:

```bash
pytest -q
ruff check src tests try.py
node --check web/static/js/api.js web/static/js/documents.js web/static/js/chat.js web/static/js/app.js

# Chạy thử CLI so sánh naive vs mix (cần GEMINI_API_KEY)
python try.py --reset
```

## Giấy phép

Phát hành theo [MIT License](LICENSE).
