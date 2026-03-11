"""FastAPI server for RAG Knowledge Graph."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from rag_kg.core.vector_store import VectorStore, Document
from rag_kg.core.knowledge_graph import KnowledgeGraphManager
from rag_kg.core.retriever import HybridRetriever
from rag_kg.core.generator import RAGGenerator

app = FastAPI(title="RAG Knowledge Graph API", version="0.1.0")

vector_store = VectorStore()
kg = KnowledgeGraphManager()
retriever = HybridRetriever(vector_store, kg)
generator = RAGGenerator(retriever)


class IngestRequest(BaseModel):
    documents: list[dict[str, str]]


class QueryRequest(BaseModel):
    query: str
    use_multi_hop: bool = False
    top_k: int = 10


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/ingest")
async def ingest(request: IngestRequest):
    docs = [Document(id=d.get("id", str(i)), content=d["content"], metadata=d.get("metadata", {})) for i, d in enumerate(request.documents)]
    vector_store.add_documents(docs)
    return {"ingested": len(docs)}


@app.post("/query")
async def query(request: QueryRequest):
    result = await generator.generate(request.query, use_multi_hop=request.use_multi_hop)
    return {
        "answer": result.text,
        "confidence": result.confidence,
        "citations": [{"doc_id": c.document_id, "score": c.relevance_score} for c in result.citations],
        "hallucination_flags": result.hallucination_flags,
    }


@app.get("/graph/stats")
async def graph_stats():
    return kg.get_stats()
