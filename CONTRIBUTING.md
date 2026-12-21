# Hướng dẫn đóng góp (Contributing)

## 1. Thiết lập môi trường (Python 3.12)

Dự án lấy **Python 3.12** làm chuẩn (`requires-python = ">=3.12,<3.14"`):

```bash
uv venv --python 3.12 .venv312
source .venv312/bin/activate
uv pip install -r requirements.txt pytest pytest-cov ruff pyright pre-commit
pre-commit install
```

Xem thêm ma trận tương thích LightRAG / RAG-Anything / Python tại [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md).

## 2. Cấu trúc kiểm thử

- `tests/unit/<package>/test_*.py` — unit test tổ chức theo module tương ứng trong `src/` và `app/`:
  - `agent/`, `ingestion/`, `rag_engines/`, `retrieval/`, `storage/`, `app/`, `frontend/`
- `tests/integration/test_lightrag_real.py` — integration test chạy với `lightrag-hku` thật (offline, dùng `HashingEmbedder` và fake LLM).
- `tests/helpers.py` — các double/hằng số dùng chung (`REPO_ROOT`, `FakeLightRAG`).

## 3. Kiểm tra trước khi commit

```bash
.venv312/bin/pytest -q -m "not integration"
.venv312/bin/pytest -q -m integration
.venv312/bin/ruff check src app cli.py tests
.venv312/bin/pyright --pythonpath .venv312/bin/python
for f in app/static/js/*.js; do node -c "$f" || exit 1; done
```

## 4. Quy ước mã nguồn & kiến trúc

- **Giới hạn kích thước module**: mọi tệp Python trong `src/` và `app/` phải **< 800 dòng** (được kiểm tra tự động trong `tests/unit/test_architecture_and_baseline.py`).
- **Xử lý ngoại lệ**: Ruff bật `S110`/`S112` cho code sản xuất — không nuốt lỗi bằng `except: pass` im lặng; luôn ghi log cảnh báo hoặc phục hồi rõ ràng.
- **Một nguồn phiên bản duy nhất**: `src/__init__.py` (`__version__`) phải đồng bộ với `pyproject.toml` và FastAPI app.
- **Không chạm dữ liệu cục bộ**: giữ nguyên `data/citation_graph/graph.json` khi chạy test.

## 5. Quy ước commit message

Dùng Conventional Commits kèm tag phiên bản ngắn gọn, mô tả rõ thay đổi kỹ thuật:

- `feat(vXX): ...` — tính năng mới
- `fix(vXX): ...` — sửa lỗi hoặc hardening
- `refactor(vXX): ...` — tái cấu trúc không đổi hành vi
- `test(vXX): ...` — bổ sung hoặc tổ chức lại kiểm thử
- `chore(vXX): ...` — CI, tooling, cấu hình, tài liệu
