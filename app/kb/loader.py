import json
from pathlib import Path

from langchain_core.documents import Document

from app.config import settings


def load_kb_entries(path: str | None = None) -> list[dict]:
    return json.loads(Path(path or settings.kb_path).read_text(encoding="utf-8"))


def load_kb_documents(path: str | None = None) -> list[Document]:
    """One KB entry == one chunk. Title is prepended so it is searchable."""
    docs = []
    for e in load_kb_entries(path):
        docs.append(
            Document(
                page_content=f"{e['title']}\n{e['content']}",
                metadata={"id": e["id"], "title": e["title"], "category": e["category"]},
            )
        )
    return docs
