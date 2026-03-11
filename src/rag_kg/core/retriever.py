"""Hybrid retriever combining vector search with knowledge graph traversal."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from rag_kg.core.vector_store import VectorStore, SearchResult
from rag_kg.core.knowledge_graph import KnowledgeGraphManager

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    documents: list[SearchResult] = field(default_factory=list)
    graph_context: str = ""
    entity_chain: list[str] = field(default_factory=list)
    reasoning_path: str = ""


class HybridRetriever:
    """Combine vector similarity search with knowledge graph traversal."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        knowledge_graph: KnowledgeGraphManager | None = None,
        vector_weight: float = 0.6,
        graph_weight: float = 0.4,
    ):
        self.vector_store = vector_store or VectorStore()
        self.knowledge_graph = knowledge_graph or KnowledgeGraphManager()
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight

    def retrieve(self, query: str, top_k: int = 10) -> RetrievalResult:
        """Retrieve relevant context using both vector search and graph traversal."""
        result = RetrievalResult(query=query)

        # Vector search
        vector_results = self.vector_store.hybrid_search(query, top_k=top_k)

        # Extract entities from query for graph traversal
        query_entities = self._extract_entities_from_query(query)
        graph_context_parts: list[str] = []
        entity_chain: list[str] = []

        for entity_name in query_entities:
            entities = self.knowledge_graph.search_entities(entity_name, limit=3)
            for entity in entities:
                entity_chain.append(entity.name)
                neighbors = self.knowledge_graph.get_neighbors(entity.id, max_depth=2)
                for related in neighbors.entities:
                    graph_context_parts.append(f"{entity.name} -> {related.name} ({related.entity_type})")
                for relation in neighbors.relations:
                    src = self.knowledge_graph.get_entity(relation.source_id)
                    tgt = self.knowledge_graph.get_entity(relation.target_id)
                    if src and tgt:
                        graph_context_parts.append(f"{src.name} [{relation.relation_type}] {tgt.name}")

        result.documents = vector_results
        result.graph_context = "\n".join(graph_context_parts) if graph_context_parts else ""
        result.entity_chain = entity_chain
        return result

    def multi_hop_retrieve(self, query: str, hops: int = 3, top_k: int = 10) -> RetrievalResult:
        """Multi-hop retrieval: follow entity chains to gather deeper context."""
        result = self.retrieve(query, top_k=top_k)
        reasoning_steps: list[str] = [f"Hop 0: Initial query - '{query}'"]

        current_entities = list(result.entity_chain)
        all_context: list[str] = [result.graph_context] if result.graph_context else []

        for hop in range(1, hops + 1):
            next_entities: list[str] = []
            for entity_name in current_entities:
                entities = self.knowledge_graph.search_entities(entity_name, limit=2)
                for entity in entities:
                    neighbors = self.knowledge_graph.get_neighbors(entity.id, max_depth=1)
                    for related in neighbors.entities:
                        if related.name not in result.entity_chain:
                            next_entities.append(related.name)
                            result.entity_chain.append(related.name)
                            for rel in neighbors.relations:
                                if rel.target_id == related.id:
                                    context_line = f"{entity.name} [{rel.relation_type}] {related.name}"
                                    all_context.append(context_line)

            reasoning_steps.append(f"Hop {hop}: Discovered entities: {next_entities[:5]}")
            current_entities = next_entities[:10]
            if not current_entities:
                break

        result.graph_context = "\n".join(all_context)
        result.reasoning_path = "\n".join(reasoning_steps)
        return result

    def _extract_entities_from_query(self, query: str) -> list[str]:
        """Extract potential entity names from a query (simple heuristic)."""
        words = query.split()
        entities: list[str] = []
        current: list[str] = []

        for word in words:
            cleaned = word.strip("?.,!;:")
            if cleaned and cleaned[0].isupper():
                current.append(cleaned)
            else:
                if current:
                    entities.append(" ".join(current))
                    current = []
        if current:
            entities.append(" ".join(current))

        return entities if entities else [query]
