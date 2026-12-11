"""Document ingestion and retrieval (the "R" in RAG).

Files (PDF, .txt, .md) are split into overlapping chunks, embedded with
ChromaDB's default local embedding model (all-MiniLM-L6-v2, runs on CPU, no
API key needed) and stored in a persistent Chroma collection. Every chunk keeps
its source file name and page number so answers can cite where they came from.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from . import config


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int | None
    score: float | None = None

    def label(self) -> str:
        return f"{self.source}, p.{self.page}" if self.page else self.source


def read_file(path: str) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text) for a file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8", errors="ignore") as f:
            return [(None, f.read())]
    raise ValueError(f"Unsupported file type: {ext} (use PDF, .txt or .md)")


def split_pages(pages: list[tuple[int | None, str]], source: str) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks: list[Chunk] = []
    for page, text in pages:
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if len(piece) < 30:  # skip headers / empty fragments
                continue
            digest = hashlib.sha1(f"{source}|{page}|{piece}".encode()).hexdigest()[:12]
            chunks.append(Chunk(id=digest, text=piece, source=source, page=page))
    return chunks


class VectorStore:
    """Thin wrapper over a persistent ChromaDB collection."""

    def __init__(self, db_dir: str | None = None, collection: str | None = None,
                 embedding_function=None):
        self.client = chromadb.PersistentClient(path=db_dir or config.DB_DIR)
        kwargs = {"metadata": {"hnsw:space": "cosine"}}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self.col = self.client.get_or_create_collection(collection or config.COLLECTION, **kwargs)

    def add_file(self, path: str, display_name: str | None = None) -> int:
        name = display_name or os.path.basename(path)
        chunks = split_pages(read_file(path), name)
        if not chunks:
            return 0
        self.col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page or 0} for c in chunks],
        )
        return len(chunks)

    def add_folder(self, folder: str) -> int:
        total = 0
        for name in sorted(os.listdir(folder)):
            if os.path.splitext(name)[1].lower() in (".pdf", ".txt", ".md"):
                total += self.add_file(os.path.join(folder, name))
        return total

    def search(self, query: str, k: int | None = None) -> list[Chunk]:
        if self.count() == 0:
            return []
        res = self.col.query(query_texts=[query], n_results=min(k or config.TOP_K, self.count()))
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                         res["metadatas"][0], res["distances"][0]):
            out.append(Chunk(id=cid, text=doc, source=meta.get("source", "?"),
                             page=meta.get("page") or None, score=round(1 - dist, 3)))
        return out

    def sources(self) -> list[str]:
        if self.count() == 0:
            return []
        metas = self.col.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("source", "?") for m in metas})

    def count(self) -> int:
        return self.col.count()

    def reset(self) -> None:
        name = self.col.name
        self.client.delete_collection(name)
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def format_context(chunks: list[Chunk]) -> str:
    """Render retrieved chunks as numbered sources [S1], [S2], ... for the prompt."""
    if not chunks:
        return "(no course material was found for this question)"
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f'<source id="S{i}" file="{c.label()}">\n{c.text}\n</source>')
    return "\n\n".join(parts)
