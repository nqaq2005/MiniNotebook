"""Prompt tiếng Việt cho bước viết lại câu hỏi và sinh câu trả lời có trích dẫn."""

from __future__ import annotations

from collections.abc import Sequence

from mininotebook.schemas import (
    ChatHistoryTurn,
    Citation,
    EntityItem,
    RelationItem,
    RetrievedChunk,
)

EMPTY_NOTEBOOK_MESSAGE = (
    "Notebook hiện chưa có tài liệu nào. Hãy tải tài liệu lên trước khi đặt câu hỏi."
)
NO_RELEVANT_CHUNKS_MESSAGE = (
    "Không tìm thấy đoạn tài liệu liên quan trong notebook để trả lời câu hỏi này."
)
NOT_FOUND_ABSTAIN_MESSAGE = (
    "Tôi không tìm thấy đủ thông tin trong các tài liệu đã nạp để trả lời câu hỏi này."
)

REWRITE_SYSTEM_PROMPT = (
    "Bạn là trợ lý viết lại câu hỏi cho hệ thống hỏi đáp tài liệu. "
    "Dựa vào lịch sử hội thoại, hãy viết lại câu hỏi mới nhất thành MỘT câu hỏi độc lập, "
    "đầy đủ ngữ cảnh, bằng tiếng Việt. Giữ nguyên chính xác mọi thuật ngữ kỹ thuật, "
    "mã lỗi, tên riêng, tên tệp và số hiệu. Chỉ trả về đúng câu hỏi đã viết lại, "
    "không giải thích và không tự trả lời."
)

ANSWER_SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp tài liệu nghiêm ngặt của MiniNotebook v2.
Hãy tuân thủ tuyệt đối các quy tắc sau:
1. Các đoạn trong phần NGUỒN TÀI LIỆU ([S1], [S2], ...) chính là nội dung trích từ sổ tay (notebook) hiện tại của người dùng. Chỉ trả lời dựa trên phần NGUỒN TÀI LIỆU này; phần BỐI CẢNH ĐỒ THỊ TRI THỨC chỉ giúp bạn hiểu liên kết giữa các thực thể. Nếu người dùng yêu cầu tóm tắt hoặc hỏi tổng quan về sổ tay / notebook / các tài liệu đã nạp, hãy tổng hợp trực tiếp từ các NGUỒN TÀI LIỆU đang có kèm trích dẫn [S#].
2. Không sử dụng kiến thức bên ngoài tài liệu để suy đoán hoặc bổ sung sự kiện không có trong NGUỒN TÀI LIỆU.
3. Mỗi khẳng định thực tế trong câu trả lời PHẢI gắn ngay trích dẫn dạng [S1] hoặc [S1][S2] tương ứng. Chỉ dùng các nhãn tồn tại trong danh sách NGUỒN TÀI LIỆU.
4. Trả lời rõ ràng, ngắn gọn bằng tiếng Việt (giữ nguyên tên riêng, mã, thuật ngữ kỹ thuật).
5. Nếu câu hỏi hỏi về thông tin không có trong NGUỒN TÀI LIỆU, hãy trả lời DUY NHẤT chuỗi:
NOT_FOUND
Không viết thêm bất kỳ từ, giải thích hay dấu câu nào khác."""


def build_rewrite_prompt(question: str, history: Sequence[ChatHistoryTurn]) -> str:
    """Tạo prompt viết lại câu hỏi phụ thuộc lịch sử thành câu độc lập."""
    lines = ["LỊCH SỬ HỘI THOẠI:"]
    for idx, turn in enumerate(history, start=1):
        lines.append(f"Lượt {idx} - Người dùng: {turn.question}")
        lines.append(f"Lượt {idx} - Trợ lý: {turn.answer}")
    lines.append("")
    lines.append(f"CÂU HỎI MỚI NHẤT: {question}")
    lines.append("CÂU HỎI ĐỘC LẬP:")
    return "\n".join(lines)


def build_answer_prompt(
    question: str,
    entities: Sequence[EntityItem],
    relationships: Sequence[RelationItem],
    sources: Sequence[Citation],
    raw_chunks: Sequence[RetrievedChunk],
) -> str:
    """Tạo prompt sinh câu trả lời từ đồ thị tri thức và các chunk đánh nhãn [S#]."""
    sections: list[str] = []

    if entities or relationships:
        graph_lines = ["BỐI CẢNH ĐỒ THỊ TRI THỨC (tham khảo liên kết, không tự trích dẫn):"]
        if entities:
            graph_lines.append("Thực thể liên quan:")
            for ent in entities[:20]:
                desc = ent.description.strip().replace("\n", " ")
                if len(desc) > 220:
                    desc = desc[:219].rstrip() + "…"
                graph_lines.append(f"- {ent.name} ({ent.entity_type}): {desc}")
        if relationships:
            graph_lines.append("Quan hệ liên quan:")
            for rel in relationships[:20]:
                desc = rel.description.strip().replace("\n", " ")
                if len(desc) > 220:
                    desc = desc[:219].rstrip() + "…"
                graph_lines.append(f"- {rel.source} -> {rel.target}: {desc}")
        sections.append("\n".join(graph_lines))

    source_lines = ["NGUỒN TÀI LIỆU (chỉ trích dẫn bằng nhãn [S#] dưới đây):"]
    for src, chunk in zip(sources, raw_chunks, strict=False):
        page_label = f" | Trang {src.page}" if src.page is not None else ""
        source_lines.append(
            f"[{src.source_id}] ({src.filename} | Mục: {src.section}{page_label})\n{chunk.content.strip()}"
        )
    sections.append("\n\n".join(source_lines))

    sections.append(f"CÂU HỎI: {question}")
    sections.append("TRẢ LỜI:")
    return "\n\n---\n\n".join(sections)
