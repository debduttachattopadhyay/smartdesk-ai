"""Build (or rebuild) the Chroma index.  Run:  python -m app.kb.ingest"""
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import settings
from app.kb.loader import load_kb_documents


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=OpenAIEmbeddings(
            model=settings.embedding_model, api_key=settings.openai_api_key
        ),
        persist_directory=settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},  # relevance = 1 - cosine distance
    )


def ingest() -> int:
    docs = load_kb_documents()
    vs = get_vectorstore()
    vs.delete_collection()          # idempotent rebuild
    vs = get_vectorstore()
    vs.add_documents(docs, ids=[d.metadata["id"] for d in docs])
    return len(docs)


if __name__ == "__main__":
    n = ingest()
    print(f"Ingested {n} chunks into '{settings.chroma_collection}' at {settings.chroma_dir}")
