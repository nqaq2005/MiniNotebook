"""Chặng 1: Chạy thử LightRAG đầu-cuối bằng Gemini API và so sánh naive vs mix."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import pymupdf

from mininotebook.config import get_settings
from mininotebook.ingestion import SectionAwareChunker, default_parser_registry
from mininotebook.rag import LightRAGEngine, QueryService
from mininotebook.schemas import ChatHistoryTurn, QueryMode

DEJAVU_FONT = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")

AURORA_MD = """# Kiến trúc Nền tảng AuroraMesh

**AuroraMesh** là nền tảng tích hợp API nội bộ phục vụ các hệ thống thanh toán và vận hành của công ty.
Kiến trúc sư trưởng thiết kế nền tảng AuroraMesh là ông **Trần Quốc Bảo** (thuộc Khối Kiến trúc Nền tảng).

## Thành phần cốt lõi và SLA

Dịch vụ cửa ngõ chính của AuroraMesh là **ChronosGateway**, chịu trách nhiệm định tuyến lưu lượng và kiểm soát giới hạn tốc độ.
Cơ sở dữ liệu chính được AuroraMesh sử dụng là **TiDB** (cụm phân tán 3 node đặt tại Hà Nội và Đà Nẵng).

| Thành phần | Công nghệ | SLA độ trễ tối đa (p95) | Ghi chú |
| --- | --- | --- | --- |
| ChronosGateway | Go / Envoy | 150ms | Định tuyến API nội bộ |
| Cơ sở dữ liệu chính | TiDB | 80ms | Lưu trữ giao dịch nhất quán |
| Bộ nhớ đệm phân tán | Redis Cluster | 15ms | Lưu phiên và rate-limit |

## Cấu hình kết nối mẫu

```yaml
# Cấu hình pool kết nối mặc định của ChronosGateway
service: ChronosGateway
database: TiDB
pool_max_conn: 64
timeout_ms: 150
```
"""

INCIDENT_TXT = """BIÊN BẢN SỰ CỐ HẠ TẦNG QUÝ 3 - MÃ LỖI ERR-5042

Ngày 18/09/2026, dịch vụ ChronosGateway thuộc nền tảng AuroraMesh ghi nhận tình trạng tăng đột biến độ trễ vượt ngưỡng SLA với mã lỗi ERR-5042.
Nguyên nhân gốc rễ được xác định nằm ở cụm Redis Cluster Đà Nẵng bị cạn kiệt kết nối đồng thời do lưu lượng tăng gấp 3 lần trong đợt khuyến mãi.

Cụm Redis Cluster Đà Nẵng do kỹ sư trưởng hạ tầng Lê Thu Hà trực tiếp quản lý và vận hành.
Sau khi phối hợp với nhóm kiến trúc, đội vận hành đã khắc phục tạm thời bằng cách tăng thông số cấu hình POOL_MAX_CONN từ 64 lên 128 và bổ sung 1 replica đọc tại Đà Nẵng.
Sự cố ERR-5042 được đóng hoàn toàn sau 42 phút gián đoạn cục bộ.
"""

POLICY_PDF_PAGES = [
    (
        "QUY CHẾ VẬN HÀNH HỆ THỐNG NĂM 2026\n\n"
        "Điều 1. Phân cấp nhân sự tại Trung tâm dữ liệu Đà Nẵng\n\n"
        "Trung tâm dữ liệu Đà Nẵng đảm nhận các cụm hạ tầng trọng yếu gồm Redis Cluster Đà Nẵng "
        "và node dự phòng của cơ sở dữ liệu TiDB. Kỹ sư trưởng hạ tầng Lê Thu Hà phụ trách trực tiếp "
        "toàn bộ cụm máy chủ và cụm Redis Cluster Đà Nẵng.\n\n"
        "Theo cơ cấu báo cáo năm 2026, Lê Thu Hà báo cáo trực tiếp cho Giám đốc Hạ tầng "
        "Phạm Hoàng Nam. Mọi thay đổi thông số trọng yếu hoặc mở rộng tài nguyên khẩn cấp trên "
        "cụm hạ tầng Đà Nẵng phải thông báo đến Phạm Hoàng Nam trong vòng 15 phút."
    ),
    (
        "Điều 2. Mục tiêu khôi phục thảm họa (RPO/RTO)\n\n"
        "Khi cụm hạ tầng tại Đà Nẵng của các dịch vụ cốt lõi như ChronosGateway gặp sự cố nghiêm trọng "
        "(mức P1), đội vận hành phải kích hoạt quy trình chuyển vùng (failover) sang cụm dự phòng Hà Nội "
        "và tuân thủ nghiêm ngặt hai mốc bắt buộc:\n\n"
        "- Mục tiêu RPO (mất mát dữ liệu tối đa cho phép): không quá 5 phút.\n"
        "- Mục tiêu RTO (thời gian khôi phục dịch vụ tối đa): không quá 30 phút kể từ lúc xác nhận P1.\n\n"
        "Sau khi hoàn tất khôi phục, báo cáo hậu kiểm (postmortem) phải được gửi cho Giám đốc Hạ tầng "
        "Phạm Hoàng Nam và Kiến trúc sư trưởng Trần Quốc Bảo trong vòng 48 giờ làm việc."
    ),
]

TRIAL_QUESTIONS: list[tuple[str, list[ChatHistoryTurn] | None]] = [
    (
        "SLA độ trễ tối đa và cơ sở dữ liệu chính của nền tảng AuroraMesh là gì?",
        None,
    ),
    (
        "Sự cố mã ERR-5042 xảy ra ở thành phần nào và thông số nào đã được chỉnh để khắc phục?",
        None,
    ),
    (
        (
            "Ai là người phụ trách cụm hạ tầng gây ra sự cố ERR-5042 trên ChronosGateway, "
            "và người đó báo cáo cho giám đốc nào?"
        ),
        None,
    ),
    (
        (
            "Khi cụm hạ tầng tại Đà Nẵng của ChronosGateway gặp sự cố nghiêm trọng, "
            "quy định RTO/RPO khôi phục trong quy chế vận hành 2026 yêu cầu những mốc nào?"
        ),
        None,
    ),
    (
        "Còn kiến trúc sư trưởng thiết kế nền tảng đó là ai?",
        [
            ChatHistoryTurn(
                question="Nền tảng AuroraMesh do dịch vụ cửa ngõ nào đảm nhiệm định tuyến?",
                answer="Dịch vụ cửa ngõ chính của AuroraMesh là ChronosGateway.",
            )
        ],
    ),
    (
        "Ngân sách quảng cáo TikTok quý 4 năm 2026 của công ty là bao nhiêu?",
        None,
    ),
]


def _write_sample_pdf(path: Path, pages: list[str], title: str) -> None:
    doc = pymupdf.open()
    doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        page.insert_font(fontname="dv", fontfile=str(DEJAVU_FONT))
        page.insert_textbox(
            pymupdf.Rect(50, 50, 545, 780),
            text,
            fontname="dv",
            fontsize=11.5,
        )
    doc.save(path)
    doc.close()


def prepare_samples(sample_dir: Path) -> list[tuple[str, str, Path]]:
    """Tạo 3 tài liệu mẫu liên kết (.md, .txt, .pdf) trong thư mục data/try_samples."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    md_path = sample_dir / "kien_truc_aurora.md"
    txt_path = sample_dir / "bien_ban_su_co_q3.txt"
    pdf_path = sample_dir / "quy_che_van_hanh_2026.pdf"

    md_path.write_text(AURORA_MD, encoding="utf-8")
    txt_path.write_text(INCIDENT_TXT, encoding="utf-8")
    _write_sample_pdf(pdf_path, POLICY_PDF_PAGES, title="Quy chế vận hành 2026")

    return [
        ("doc_aurora_md", "doc_aurora_md.md", md_path),
        ("doc_incident_txt", "doc_incident_txt.txt", txt_path),
        ("doc_policy_pdf", "doc_policy_pdf.pdf", pdf_path),
    ]


async def run_trial(
    notebook_id: str,
    reset: bool,
    chat_model: str | None = None,
) -> None:
    settings = get_settings()
    if chat_model:
        settings = settings.model_copy(update={"chat_llm_model": chat_model})
    if not settings.gemini_api_key.strip():
        raise SystemExit("Thiếu GEMINI_API_KEY trong .env — không thể chạy try.py.")

    sample_dir = settings.data_dir / "try_samples"
    samples = prepare_samples(sample_dir)
    file_map = {file_label: path.name for _, file_label, path in samples}

    print(f"=== MiniNotebook v2 — Chặng 1 Trial (notebook={notebook_id}) ===")
    print(
        f"Models: extract={settings.extract_llm_model} | "
        f"chat={settings.chat_llm_model} | embed={settings.embedding_model} "
        f"(dim={settings.embedding_dim})"
    )

    engine = LightRAGEngine(settings)
    query_service = QueryService(
        settings,
        engine,
        resolve_filename=lambda fp: file_map.get(fp),
    )

    try:
        if reset:
            print(f"[Reset] Xóa workspace cũ: {notebook_id}")
            await engine.delete_notebook(notebook_id)

        already_has_docs = await engine.has_documents(notebook_id)
        if already_has_docs and not reset:
            print("[Skip Ingest] Notebook đã có tài liệu đã xử lý; dùng lại chỉ mục hiện có.")
        else:
            registry = default_parser_registry()
            chunker = SectionAwareChunker(
                max_chars=settings.chunk_max_chars,
                overlap_chars=settings.chunk_overlap_chars,
                min_chars=settings.chunk_min_chars,
            )
            print("\n--- BƯỚC 1: NẠP TÀI LIỆU ---")
            total_t0 = time.perf_counter()
            for doc_id, file_label, path in samples:
                t0 = time.perf_counter()
                parsed = registry.parse(path)
                chunks = chunker.chunk(parsed)
                await engine.insert_chunks(notebook_id, doc_id, file_label, chunks)
                elapsed = time.perf_counter() - t0
                pages_info = f"{parsed.page_count} trang" if parsed.page_count else "không phân trang"
                print(
                    f"  + {path.name} ({pages_info}, {len(chunks)} chunks) -> "
                    f"processed trong {elapsed:.2f}s"
                )
            print(f"Tổng thời gian nạp: {time.perf_counter() - total_t0:.2f}s")

        print("\n--- BƯỚC 2: SO SÁNH NAIVE VS MIX ---")
        modes: tuple[QueryMode, ...] = ("naive", "mix")
        for idx, (question, history) in enumerate(TRIAL_QUESTIONS, start=1):
            print(f"\n[Câu {idx}] {question}")
            for mode in modes:
                t0 = time.perf_counter()
                result = await query_service.ask(
                    notebook_id,
                    question,
                    mode=mode,
                    history=history,
                )
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{mode.upper()}] {elapsed:.2f}s | abstained={result.abstained} | "
                    f"entities={len(result.graph.entities)} | "
                    f"relations={len(result.graph.relationships)} | "
                    f"sources={len(result.sources)} | cited={len(result.citations)}"
                )
                if result.rewritten_question != result.question:
                    print(f"    Viết lại: {result.rewritten_question}")
                if result.citations:
                    cite_summary = "; ".join(
                        f"[{c.source_id}] {c.filename} ({c.section}"
                        + (f", tr.{c.page}" if c.page else "")
                        + ")"
                        for c in result.citations
                    )
                    print(f"    Trích dẫn: {cite_summary}")
                print(f"    Trả lời: {result.answer}")
    finally:
        await engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thử MiniNotebook v2 đầu-cuối (Chặng 1).")
    parser.add_argument("--notebook", default="try_phase1", help="Tên workspace LightRAG.")
    parser.add_argument("--reset", action="store_true", help="Xóa workspace cũ trước khi nạp lại.")
    parser.add_argument(
        "--chat-model",
        default=None,
        help="Ghi đè CHAT_LLM_MODEL tạm thời khi chạy thử.",
    )
    args = parser.parse_args()
    asyncio.run(run_trial(args.notebook, reset=args.reset, chat_model=args.chat_model))


if __name__ == "__main__":
    main()
