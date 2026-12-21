from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeLightRAG:
    """In-memory LightRAG double for unit testing without lightrag-hku or torch."""

    def __init__(self) -> None:
        self.docs: Dict[str, str] = {}
        self.deleted: List[str] = []

    async def ainsert(self, texts: Any, ids: Optional[List[str]] = None) -> None:
        text_list = [texts] if isinstance(texts, str) else list(texts)
        if ids is None:
            ids = [f"doc_{len(self.docs) + i}" for i in range(len(text_list))]
        for doc_id, text in zip(ids, text_list, strict=False):
            self.docs[str(doc_id)] = str(text)

    async def aquery(self, query: str, param: Any = None) -> str:
        q_words = {w.strip(".,?!:;()[]\"'") for w in query.lower().split() if w.strip()}
        matched = [
            text
            for text in self.docs.values()
            if q_words & {w.strip(".,?!:;()[]\"'") for w in text.lower().split() if w.strip()}
        ]
        return "-----Document Chunks-----\n" + "\n".join(matched)

    async def adelete_by_doc_id(self, doc_id: str) -> None:
        self.deleted.append(doc_id)
        self.docs.pop(doc_id, None)
