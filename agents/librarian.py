from __future__ import annotations
from typing import List, Dict
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
PERSIST_DIR = "vectorstore/.chroma"

def build_or_load_collection(name: str = "second_brain") -> chromadb.Collection:
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    try:
        return client.create_collection(name=name, embedding_function=ef, metadata={"hnsw:space":"cosine"})
    except Exception:
        return client.get_collection(name=name, embedding_function=ef)

def ingest_dir(content_dir: str = "data/raw", collection_name="second_brain") -> int:
    col = build_or_load_collection(collection_name)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    paths = list(Path(content_dir).glob("**/*.*"))
    n_added = 0
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="ignore")
        chunks = splitter.split_text(text)
        ids = [f"{p.stem}-{i}" for i in range(len(chunks))]
        metadatas = [{"source": str(p), "kind": p.suffix.lstrip(".")} for _ in chunks]
        col.add(ids=ids, documents=chunks, metadatas=metadatas)
        n_added += len(chunks)
    return n_added

def search(query: str, k: int = 4, collection_name="second_brain") -> List[Dict]:
    col = build_or_load_collection(collection_name)
    res = col.query(query_texts=[query], n_results=k)
    out = []
    for i, _id in enumerate(res["ids"][0]):
        out.append({
            "id": _id,
            "document": res["documents"][0][i],
            "metadata": res["metadatas"][0][i],
            "distance": res["distances"][0][i],
            "similarity": 1 - res["distances"][0][i],
        })
    return out
