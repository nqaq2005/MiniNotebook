<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/branding/logo-dark.svg">
    <img src="docs/branding/logo.svg" alt="MiniNotebook" width="520">
  </picture>
</p>

<p align="center">
  <strong>Trợ lý nghiên cứu khoa học và sổ tay Markdown dựa trên Multimodal Graph-RAG (LightRAG + RAG-Anything)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Version" />
  <a href="https://github.com/nqaq2005/MiniNotebook/actions/workflows/ci.yml">
    <img src="https://github.com/nqaq2005/MiniNotebook/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/FastAPI-0.112+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LightRAG-Graph--RAG-6D28D9?style=for-the-badge" alt="LightRAG" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <a href="https://colab.research.google.com/github/nqaq2005/MiniNotebook/blob/dev/notebooks/MiniNotebook_Colab.ipynb">
    <img src="https://img.shields.io/badge/Colab-Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab" />
  </a>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

MiniNotebook là hệ thống hỗ trợ đọc hiểu, đối chiếu và tổng hợp tài liệu khoa học đa phương thức (văn bản, hình vẽ, bảng biểu, công thức), đồng thời tích hợp không gian ghi chú **Markdown** lấy cảm hứng từ **Obsidian**.

---

## Mục lục

- [Cài đặt và khởi chạy](#cài-đặt-và-khởi-chạy)
  - [Phương án 1: Docker Compose (khuyến nghị)](#phương-án-1-docker-compose-khuyến-nghị)
  - [Phương án 2: Môi trường Python cục bộ](#phương-án-2-môi-trường-python-cục-bộ)
  - [Phương án 3: Google Colab (1-Click GPU + Google Drive)](#phương-án-3-google-colab-1-click-gpu--google-drive)
- [Giao diện dòng lệnh (CLI)](#giao-diện-dòng-lệnh-cli)
- [Tính năng chính](#tính-năng-chính)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Phím tắt](#phím-tắt)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Kiểm thử](#kiểm-thử)
- [Bảo mật và Endpoint cục bộ](#bảo-mật-và-endpoint-cục-bộ)
- [Giấy phép và ghi nhận](#giấy-phép-và-ghi-nhận)

---

## Cài đặt và khởi chạy

### Phương án 1: Docker Compose (khuyến nghị)

Docker Compose đóng gói ứng dụng **FastAPI Web App** cùng lưu trữ đồ thị tri thức và vector cục bộ của **LightRAG** (không cần dịch vụ cơ sở dữ liệu ngoài).

```bash
# 1. Tạo tệp cấu hình từ tệp mẫu
cp .env.example .env

# 2a. Chạy với Gemini / OpenAI / Ollama cài sẵn trên máy host:
docker compose up -d --build

# 2b. Chạy 100% cục bộ kèm Ollama đóng gói sẵn trong Docker (context 16384):
#     Đặt LLM_PROVIDER=ollama, LLM_BASE_URL=http://ollama:11434/v1 và LLM_MODEL=hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M trong .env
docker compose --profile ollama up -d --build
docker exec -it mininotebook_ollama ollama pull hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M

# 2c. Nếu máy có GPU NVIDIA (đã cài nvidia-container-toolkit):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile ollama up -d --build
```

*(Nếu dùng Ollama cài trực tiếp trên máy host, hãy khởi chạy Ollama với `OLLAMA_CONTEXT_LENGTH=16384` và đặt `LLM_BASE_URL=http://host.docker.internal:11434/v1` trong `.env`. Trên Linux, Ollama mặc định chỉ lắng nghe `127.0.0.1:11434`, nên cần đặt thêm `OLLAMA_HOST=<địa_chỉ_bridge_Docker>` — vd `172.17.0.1:11434`, tránh mở `0.0.0.0` trên mạng công cộng — để container Docker kết nối được tới host.)*

> **Nâng cấp Docker từ bản cũ dùng thư mục `./data`:** `docker-compose.yml` mặc định dùng named volume `mininotebook_data:/app/data` để tránh lỗi quyền ghi non-root (`uid 1000`). Nếu bạn đã có dữ liệu sẵn trong `./data` từ bản trước, hãy chuyển dữ liệu vào volume:
> ```bash
> docker compose up -d --no-start
> docker compose cp ./data/. app:/app/data
> docker compose up -d
> ```
> *(Hoặc nếu muốn giữ bind mount trực tiếp `./data`, chạy `mkdir -p data && chown -R 1000:1000 data` trên host rồi đổi dòng volume trong `docker-compose.yml` thành `./data:/app/data`.)*

Sau khi khởi động, truy cập các địa chỉ sau:

| Dịch vụ | Địa chỉ |
| :--- | :--- |
| Giao diện web MiniNotebook | <http://localhost:8000> |
| Tài liệu API (Swagger) | <http://localhost:8000/docs> |

### Phương án 2: Môi trường Python cục bộ

**Yêu cầu**: **Python 3.12** (`requires-python = ">=3.12,<3.14"`). *(Khuyến nghị **3.12** cho cả Docker và phát triển cục bộ; Google Colab hiện dùng **3.13**, nơi `rapidocr-onnxruntime` chưa có sẵn wheel nên PDF không có lớp text cần nạp qua ArXiv HTML hoặc MinerU — xem thêm [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md).)*

```bash
# 1. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# 2. Cài đặt đầy đủ phụ thuộc (bao gồm lightrag-hku, raganything, numpy)
pip install -r requirements.txt

# 3. Cấu hình biến môi trường
cp .env.example .env

# 4. Khởi động server Uvicorn
uvicorn app.server:app --reload --port 8000
```

Truy cập ứng dụng tại <http://localhost:8000>.

### Phương án 3: Google Colab (1-Click GPU + Google Drive)

Mở trực tiếp notebook [notebooks/MiniNotebook_Colab.ipynb](./notebooks/MiniNotebook_Colab.ipynb) trên Google Colab để chạy không cần cài đặt cục bộ:

- **2 cấu hình phần cứng (Profiles)**:
  - `t4_15gb_lightrag`: LightRAG + RAG-Anything Multimodal Graph-RAG + `Qwen3-Embedding-0.6B` & `Qwen3-Reranker-0.6B` (~3–4 GB VRAM).
  - `gpu_24gb_multimodal_vl`: LightRAG + RAG-Anything + `Qwen3-VL-Embedding-2B` & `Qwen3-VL-Reranker-2B` (cho L4 / A100).
- **LLM / VLM API**: Chạy trực tiếp model **Unsloth GGUF** qua Ollama ngay trên Colab, hoặc dùng Gemini / OpenAI-compatible API.
- **Đồng bộ Google Drive an toàn**: Dữ liệu chạy trên ổ đĩa cục bộ `/content/mininotebook_data` và tự động sao lưu sang `/content/drive/MyDrive/MiniNotebook` qua `DriveSync` (dùng chung I/O lock với LightRAG và tự động nạp lại storage khi pull).

---

## Giao diện dòng lệnh (CLI)

Công cụ `cli.py` phục vụ tự động hóa và chạy thử nghiệm hàng loạt:

```bash
# Tải và lập chỉ mục bài báo từ ArXiv theo từ khóa hoặc ID
python cli.py ingest -q "3D Gaussian Splatting" -n 2

# Đồng bộ các tệp PDF đã đặt trong data/raw_pdfs/
python cli.py sync-local

# Đặt câu hỏi nghiên cứu (5 chế độ LightRAG: hybrid, mix, local, global, naive)
python cli.py ask -q "So sánh các phương pháp tối ưu trong 3D Gaussian Splatting" --mode hybrid

# Quản lý & làm việc với nhiều sổ tay độc lập (--notebook / -N)
python cli.py notebooks list
python cli.py notebooks create --title "Robotics" --id robotics
python cli.py ingest -q "Diffusion Policy" -n 2 --notebook robotics

# Đồng bộ dữ liệu thủ công với Google Drive (khi bật DRIVE_SYNC_DIR)
python cli.py sync pull
python cli.py sync push
python cli.py sync status

# Xem thống kê thư viện, số phân đoạn và đồ thị trích dẫn
python cli.py stats

# Lập lại chỉ mục cho toàn bộ tài liệu hiện có
python cli.py reindex

# Chạy đánh giá định lượng (LightRAG Retrieval Mode Ablation)
python cli.py eval
```

---

## Tính năng chính

### 1. Sổ tay Markdown song song với khung hỏi đáp

- **Soạn thảo cạnh khung chat**: ghi chú ý tưởng và tóm tắt tài liệu ngay bên cạnh phần hỏi đáp.
- **Hội thoại đa lượt (Multi-Turn Conversational RAG)**: Tự động giải quyết đại từ/đồng tham chiếu từ lịch sử hội thoại (`history` tối đa 6 tin nhắn / ~3 lượt hỏi–đáp gần nhất trong `sessionStorage`) để hỏi xoáy sâu liên tiếp mà không tốn thêm vòng gọi LLM.
- **Đa Sổ tay Nghiên cứu (Multi-Notebook Workspaces)**: Tạo, đổi tên, chuyển đổi và xóa nhiều sổ tay độc lập (`data/notebooks/<slug>/`) trên cùng server, dùng chung Embedder & Reranker trong RAM/VRAM.
- **Giao diện ES Modules & 100% Air-Gapped Offline**: Chạy mượt mà ngay cả khi cắt Internet hoàn toàn nhờ `offline-utilities.css` và `markdown-fallback.js` tích hợp sẵn.
- **Ba chế độ xem**: chỉ soạn thảo (*Editor only*), chia đôi xem trước (*Split view*) và xem trước tài liệu (*Preview document*).
- **Chèn vào Markdown**: đưa nội dung tổng hợp cùng trích dẫn vào bản ghi chú chỉ với một thao tác, tự động lưu qua `localStorage`.

### 2. Phân tích tài liệu đa phương thức & Phân đoạn theo mục

- **ArXiv HTML-first (`ArxivHTMLParser`)**: ưu tiên bóc tách trực tiếp HTML LaTeXML tại `https://arxiv.org/html/{id}` (giữ nguyên cấu trúc mục, LaTeX, bảng Markdown và tải hình vẽ cho VLM), tự động fallback sang PDF khi bài báo chưa có bản HTML (`ARXIV_PREFER_HTML=true`).
- **RAG-Anything + MinerU + VLM** (có fallback về `PyMuPDF4LLM` + `RapidOCR`): trích xuất văn bản, hình ảnh (kể cả hình không có caption), bảng biểu và công thức toán học từ PDF.
- **Chạy nền bất đồng bộ (Async Job + Polling)**: Web UI nạp bài báo qua `/api/ingest/async`, `/api/upload/async` và theo dõi tiến độ tại `/api/jobs/{job_id}`, loại bỏ lỗi timeout `HTTP 524` khi đi qua reverse proxy / Cloudflare Tunnel.
- **`SectionAwareChunker`**: phân đoạn theo cấu trúc mục học thuật (`Abstract`, `Introduction`, `Methodology`, `Experiments`, `Conclusion`), tự động loại bỏ nhiễu từ phần `References`/`Bibliography` và lưu đường dẫn ảnh hình vẽ trên metadata của chunk.
- **Nguồn nạp tài liệu**: nạp từ **ArXiv** theo từ khóa/ID (tự động chuyển sang **OpenAlex** khi gặp giới hạn 429) hoặc tải trực tiếp tệp PDF cục bộ.

### 3. LightRAG Graph-RAG, Multimodal Reranking & Kiểm định trích dẫn

- **5 chế độ truy xuất LightRAG**: `hybrid`, `mix`, `local`, `global`, `naive`, kết hợp đồ thị tri thức (Knowledge Graph) và chỉ mục vector (`NanoVectorDB`).
- **Tách riêng query/document embedding & reranking đa phương thức**:
  - Embedding: mặc định dùng `intfloat/multilingual-e5-large` (đa ngữ Việt/Anh qua FastEmbed ONNX, tự gắn tiền tố `query: ` / `passage: `) hoặc `Qwen3-Embedding` / `Qwen3-VL-Embedding` trên GPU. Hình ảnh được VLM mô tả sang văn bản trước khi lập chỉ mục trong LightRAG; callback embedding tự động tách đường `embed_query()` khi truy vấn và `embed_documents()` khi lập chỉ mục.
  - **Lưu ý khi đổi `EMBEDDING_MODEL` / `EMBEDDING_BACKEND`**: LightRAG đặt thư mục chỉ mục theo `{model_name}_{dim}` (ví dụ `intfloat_multilingual-e5-large_1024`), nên khi đổi sang model mới thư viện cũ sẽ hiển thị rỗng cho tới khi bạn chạy `python cli.py reindex` (và `python cli.py reindex --notebook <id>` cho từng sổ tay tùy chỉnh, ví dụ `robotics`).
  - Reranking: `Qwen3-VL-Reranker` chấm điểm trực tiếp cả văn bản lẫn ảnh hình vẽ (`image_paths`) khi chunk gắn liền với hình, có fallback sang `FastEmbed` ONNX Cross-Encoder.
- **Quy trình Agentic 4 giai đoạn**: `decompose_query` → `retrieve_evidence` → `synthesize_answer` (NDJSON streaming) → `verify_grounding` (kiểm định trích dẫn `[paper_id: Section, p.X]` và độ trùng khớp ngữ cảnh).

---

## Kiến trúc hệ thống

![MiniNotebook Multimodal Graph-RAG Architecture](docs/architecture.svg)

- **Tài liệu REST API & CLI**: [docs/API_REFERENCE.md](docs/API_REFERENCE.md)
- **Tài liệu từng Module / Lớp / Hàm**: [docs/FUNCTIONS_REFERENCE.md](docs/FUNCTIONS_REFERENCE.md)
- **Ma trận tương thích Python / LightRAG**: [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)
- **Hướng dẫn đóng góp & phát triển**: [CONTRIBUTING.md](CONTRIBUTING.md)

---

## Phím tắt

| Phím tắt | Chức năng | Mô tả |
| :--- | :--- | :--- |
| `Ctrl + M` | Đóng/mở ghi chú Markdown | Bật hoặc tắt khung soạn thảo từ bất kỳ vị trí nào. |
| `Ctrl + Shift + S` | Đóng/mở tab Nguồn tài liệu | Thu gọn hoặc mở rộng danh sách bài báo bên trái. |
| `Ctrl + I` | Đóng/mở Cài đặt | Mở hộp thoại tùy chỉnh LLM, Base URL, chế độ suy luận và ngôn ngữ. |
| `Ctrl + B` | In đậm văn bản | Chèn cú pháp `**văn bản**` trong ô soạn thảo ghi chú. |
| `Tab` | Thụt lề văn bản | Thêm 2 dấu cách mà không làm mất focus khỏi khung soạn thảo. |
| `Esc` | Đóng nhanh hộp thoại/Drawer | Đóng hộp thoại cài đặt, khung chi tiết nguồn hoặc menu thả xuống. |

---

## Cấu trúc dự án

```
MiniNotebook/
├── app/
│   ├── index.html                  # Giao diện web chính (HTML5 + Tailwind CSS)
│   ├── jobs.py                     # Background job runner & log filter
│   ├── server.py                   # FastAPI server (Auth, CORS, CSP Report-Only, REST, NDJSON streaming)
│   ├── uploads.py                  # Xác thực PDF, lưu trữ theo hash & rollback theo ref-count
│   └── static/
│       ├── css/                    # CSS theo module (tokens, base, components, markdown, offline-utilities)
│       ├── img/                    # Branding icons & PWA manifest (favicon.svg, favicon.ico, apple-touch-icon.png, icon-192/512.png, site.webmanifest)
│       └── js/                     # ES Modules (state, api, i18n, theme, ui, chat, sources, notebooks, markdown-editor, markdown-fallback)
├── docs/
│   ├── branding/                   # Logo SVG/PNG lockups & social preview (logo.svg, logo-dark.svg, logo-mark.svg, png/social-preview.png)
│   ├── API_REFERENCE.md            # Đặc tả đầy đủ REST API, NDJSON stream và CLI
│   ├── COMPATIBILITY.md            # Ma trận tương thích LightRAG / RAG-Anything / Python
│   ├── FUNCTIONS_REFERENCE.md      # Tài liệu tham chiếu từng module, lớp và hàm
│   ├── architecture.svg            # Sơ đồ kiến trúc dạng vector (VI)
│   └── architecture_en.svg         # Sơ đồ kiến trúc dạng vector (EN)
├── notebooks/
│   └── MiniNotebook_Colab.ipynb    # Colab GPU 1-Click Launcher + DriveSync
├── src/
│   ├── agent/                      # AgentNodes (nodes.py), LLMClient (llm_client.py), citations.py, state.py, workflow.py
│   ├── config.py                   # Cấu hình tập trung (Pydantic BaseSettings)
│   ├── evaluation/                 # Pipeline đánh giá định lượng (LightRAG Mode Ablation)
│   ├── indexing/                   # Embedder protocol, FastEmbedder, CitationGraphStore (NetworkX)
│   ├── ingestion/                  # ArXiv/OpenAlex fetcher, AcademicPDFParser, SectionAwareChunker
│   ├── models/                     # Pydantic schemas & Qwen3 / Qwen3-VL backends
│   ├── rag_engines/                # LightRAGEngine (lightrag_engine.py, loop_runner.py, ingest_mixin.py, query_mixin.py, vlm_client.py, sidecar_store.py)
│   ├── retrieval/                  # CrossEncoderReranker (Qwen3-VL / FastEmbed ONNX / Lexical)
│   └── storage/                    # NotebookManager (multi-notebook isolation) & DriveSync
├── data/                           # Dữ liệu cục bộ (mount qua Docker Volume hoặc DriveSync)
│   ├── raw_pdfs/                   # Tệp PDF gốc
│   ├── parsed_md/                  # Nội dung đã phân tích (Markdown + ảnh trích xuất)
│   ├── models_cache/               # Cache trọng số mô hình
│   ├── citation_graph/             # Đồ thị trích dẫn (graph.json)
│   ├── lightrag_storage/           # Knowledge Graph, NanoVectorDB và chunk sidecar (default notebook)
│   └── notebooks/                  # Không gian dữ liệu cô lập cho từng sổ tay tùy chỉnh (<slug>/)
├── tests/
│   ├── unit/                       # Unit test tổ chức theo module (agent, app, frontend, ingestion, rag_engines, retrieval, storage)
│   ├── integration/                # Integration test chạy với LightRAG thật
│   ├── helpers.py                  # Shared doubles (FakeLightRAG, REPO_ROOT)
│   └── conftest.py                 # Fixture cô lập dữ liệu & DNS giả lập offline
├── cli.py                          # Giao diện dòng lệnh
├── CONTRIBUTING.md                 # Hướng dẫn phát triển & quy ước commit
├── Dockerfile                      # Container Python 3.12-slim
├── docker-compose.yml              # Điều phối Web App
├── pyproject.toml / requirements.txt
└── .env.example                    # Mẫu biến môi trường
```

---

## Kiểm thử

```bash
# Chạy bộ unit test (không cần LightRAG thật)
pytest -q -m "not integration"

# Chạy bộ integration test (cần cài lightrag-hku & raganything)
pytest -q -m integration

# Kiểm tra lint và kiểu dữ liệu
ruff check src app cli.py tests
pyright

# Kiểm tra cú pháp JavaScript
for f in app/static/js/*.js; do node -c "$f" || exit 1; done
```

---

## Bảo mật và Endpoint cục bộ

- **`API_AUTH_TOKEN`**: Bearer token tùy chọn bảo vệ toàn bộ route `/api/*` (tự động tạo trên tunnel công khai của Colab). Dán token vào **Settings -> Server Auth Token** trên giao diện web.
- **`CORS_ALLOW_ORIGINS`**: Danh sách origin được phép gọi API (mặc định `http://localhost:8000,http://127.0.0.1:8000`).
- **`ALLOW_PRIVATE_LLM_URLS`**: Đặt `true` trong `.env` nếu muốn cho phép client cấu hình endpoint OpenAI-compatible nội bộ từ giao diện web. Các `LLM_BASE_URL` / `VLM_BASE_URL` cấu hình sẵn phía server được phép tự động.

---

## Giấy phép và ghi nhận

- **Giấy phép phần mềm**: phát hành theo [MIT License](./LICENSE).
- **Phát triển độc lập (clean-room)**: xây dựng từ đầu bằng Python/FastAPI và HTML/Tailwind/JavaScript thuần.
- **Font chữ**: sử dụng **Plus Jakarta Sans** và **Inter** (SIL Open Font License).
