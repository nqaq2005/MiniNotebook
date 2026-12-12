from typing import Dict

from src.models.schemas import RetrievedPassage


def passage_to_dict(p: RetrievedPassage) -> Dict:
    """Public JSON representation of a retrieved passage."""
    return {
        "citation_tag": p.citation_tag,
        "paper_id": p.chunk.paper_id,
        "paper_title": p.chunk.paper_title,
        "section_title": p.chunk.section_title,
        "page_numbers": p.chunk.page_numbers,
        "content": p.chunk.content,
        "rerank_score": round(p.rerank_score, 4),
        "dense_score": round(p.dense_score, 4),
        "sparse_score": round(p.sparse_score, 4),
    }
