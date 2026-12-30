import os
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()

DOCS = ("README.md", "REPORT.md", "DESCRIPTION.txt")
COLLECTION_NAME = "project-knowledge"


def _collection():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for embedding and retrieval.")
    data_dir = Path(os.getenv("VECTOR_DB_DIR", "data/chroma"))
    data_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(data_dir))
    embedding_function = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )


def index_project_docs(root: Path | None = None) -> int:
    root = root or Path(__file__).resolve().parent
    collection = _collection()
    indexed = 0
    for name in DOCS:
        path = root / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        chunks = [text[i : i + 1200] for i in range(0, len(text), 1000)]
        collection.delete(where={"source": name})
        if not chunks:
            continue
        collection.upsert(
            ids=[f"{name}:{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": name} for _ in chunks],
        )
        indexed += len(chunks)
    return indexed


def search_knowledge(query: str, limit: int = 3) -> str:
    collection = _collection()
    if collection.count() == 0:
        return "Knowledge base is empty. Run `python -c \"from knowledge import index_project_docs; print(index_project_docs())\"` first."
    matches = collection.query(
        query_texts=[query],
        n_results=min(limit, collection.count()),
        include=["documents", "metadatas"],
    )
    documents = matches.get("documents", [[]])[0]
    metadatas = matches.get("metadatas", [[]])[0]
    return "\n\n".join(
        f"[{metadata['source']}] {document}"
        for metadata, document in zip(metadatas, documents)
    )


if __name__ == "__main__":
    print(f"Indexed {index_project_docs()} document chunks.")
