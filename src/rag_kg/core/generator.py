"""RAG generator with citation tracking and hallucination detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import anthropic

from rag_kg.core.retriever import HybridRetriever, RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    document_id: str
    content_snippet: str
    relevance_score: float


@dataclass
class GenerationResult:
    text: str
    citations: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    hallucination_flags: list[str] = field(default_factory=list)
    retrieval_info: RetrievalResult | None = None


class RAGGenerator:
    """Generate answers with citation tracking and hallucination detection."""

    def __init__(self, retriever: HybridRetriever, model: str = "claude-sonnet-4-6"):
        self.retriever = retriever
        self.model = model
        self._client = anthropic.AsyncAnthropic()

    async def generate(self, query: str, use_multi_hop: bool = False) -> GenerationResult:
        """Generate an answer with retrieved context."""
        if use_multi_hop:
            retrieval = self.retriever.multi_hop_retrieve(query)
        else:
            retrieval = self.retriever.retrieve(query)

        context = self._build_context(retrieval)
        answer = await self._generate_answer(query, context)
        citations = self._extract_citations(answer, retrieval)
        hallucinations = await self._detect_hallucinations(answer, context)

        confidence = self._calculate_confidence(retrieval, hallucinations)

        return GenerationResult(
            text=answer,
            citations=citations,
            confidence=confidence,
            hallucination_flags=hallucinations,
            retrieval_info=retrieval,
        )

    def _build_context(self, retrieval: RetrievalResult) -> str:
        """Build context string from retrieval results."""
        parts: list[str] = []

        for i, result in enumerate(retrieval.documents):
            parts.append(f"[Source {i+1}] (score: {result.score:.2f})\n{result.document.content}")

        if retrieval.graph_context:
            parts.append(f"\n[Knowledge Graph Context]\n{retrieval.graph_context}")

        if retrieval.reasoning_path:
            parts.append(f"\n[Reasoning Path]\n{retrieval.reasoning_path}")

        return "\n\n".join(parts)

    async def _generate_answer(self, query: str, context: str) -> str:
        """Generate an answer using the LLM with retrieved context."""
        system = (
            "You are a precise research assistant. Answer based ONLY on the provided context. "
            "Cite sources using [Source N] notation. If the context doesn't contain enough "
            "information, say so explicitly. Never fabricate information."
        )
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=system,
            messages=[
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )
        return response.content[0].text

    def _extract_citations(self, answer: str, retrieval: RetrievalResult) -> list[Citation]:
        """Extract citations from the generated answer."""
        citations: list[Citation] = []
        import re
        source_refs = re.findall(r"\[Source (\d+)\]", answer)

        for ref in set(source_refs):
            idx = int(ref) - 1
            if 0 <= idx < len(retrieval.documents):
                doc = retrieval.documents[idx]
                citations.append(Citation(
                    document_id=doc.document.id,
                    content_snippet=doc.document.content[:200],
                    relevance_score=doc.score,
                ))
        return citations

    async def _detect_hallucinations(self, answer: str, context: str) -> list[str]:
        """Detect potential hallucinations in the generated answer."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=(
                "You are a fact-checker. Compare the answer against the context. "
                "List any claims in the answer that are NOT supported by the context. "
                "Return only unsupported claims, one per line. Return 'NONE' if all claims are supported."
            ),
            messages=[
                {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}\n\nList unsupported claims:"},
            ],
        )
        text = response.content[0].text.strip()
        if text.upper() == "NONE":
            return []
        return [line.strip() for line in text.split("\n") if line.strip()]

    def _calculate_confidence(self, retrieval: RetrievalResult, hallucinations: list[str]) -> float:
        """Calculate confidence score based on retrieval quality and hallucination count."""
        if not retrieval.documents:
            return 0.0
        avg_score = sum(r.score for r in retrieval.documents) / len(retrieval.documents)
        hallucination_penalty = len(hallucinations) * 0.15
        graph_bonus = 0.1 if retrieval.graph_context else 0.0
        return max(0.0, min(1.0, avg_score - hallucination_penalty + graph_bonus))
