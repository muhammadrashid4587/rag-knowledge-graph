"""Vector store using ChromaDB with hybrid search."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class Document(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any] = {}
    embedding: list[float] | None = None


@dataclass
class SearchResult:
    document: Document
    score: float
    match_type: str = "semantic"


class VectorStore:
    """Vector store with hybrid dense+sparse search and re-ranking."""

    def __init__(self, collection_name: str = "default", persist_dir: str = "./chroma_data"):
        self._collection_name = collection_name
        self._persist_dir = persist_dir
        self._documents: dict[str, Document] = {}
        self._client = None
        self._collection = None

    def _ensure_client(self) -> None:
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def add_documents(self, documents: list[Document]) -> None:
        """Add documents to the vector store."""
        self._ensure_client()
        ids = [doc.id for doc in documents]
        contents = [doc.content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        self._collection.add(documents=contents, ids=ids, metadatas=metadatas)
        for doc in documents:
            self._documents[doc.id] = doc
        logger.info(f"Added {len(documents)} documents to {self._collection_name}")

    def search(self, query: str, top_k: int = 10, metadata_filter: dict[str, Any] | None = None) -> list[SearchResult]:
        """Perform semantic search with optional metadata filtering."""
        self._ensure_client()
        kwargs: dict[str, Any] = {"query_texts": [query], "n_results": top_k}
        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self._collection.query(**kwargs)
        search_results: list[SearchResult] = []

        if results and results["ids"]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # Convert distance to similarity
                content = results["documents"][0][i] if results["documents"] else ""
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}

                doc = Document(id=doc_id, content=content, metadata=metadata)
                search_results.append(SearchResult(document=doc, score=score, match_type="semantic"))

        return search_results

    def hybrid_search(self, query: str, top_k: int = 10, keyword_weight: float = 0.3) -> list[SearchResult]:
        """Hybrid search combining dense (semantic) and sparse (keyword) results."""
        semantic_results = self.search(query, top_k=top_k * 2)

        # Keyword scoring
        query_terms = set(query.lower().split())
        for result in semantic_results:
            content_terms = set(result.document.content.lower().split())
            keyword_overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
            result.score = (1 - keyword_weight) * result.score + keyword_weight * keyword_overlap
            result.match_type = "hybrid"

        semantic_results.sort(key=lambda r: r.score, reverse=True)
        return semantic_results[:top_k]

    def delete(self, document_ids: list[str]) -> None:
        self._ensure_client()
        self._collection.delete(ids=document_ids)
        for did in document_ids:
            self._documents.pop(did, None)

    def count(self) -> int:
        self._ensure_client()
        return self._collection.count()
