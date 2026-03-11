"""Example: Ingest documents and query with RAG + Knowledge Graph."""

import asyncio

from rag_kg.core.vector_store import VectorStore, Document
from rag_kg.core.knowledge_graph import KnowledgeGraphManager, Entity, Relation
from rag_kg.core.retriever import HybridRetriever
from rag_kg.core.generator import RAGGenerator


async def main():
    # Set up stores
    vector_store = VectorStore(collection_name="demo")
    kg = KnowledgeGraphManager()

    # Add documents
    docs = [
        Document(id="doc1", content="Transformers use self-attention mechanisms to process sequences in parallel, unlike RNNs."),
        Document(id="doc2", content="BERT is a transformer-based model pre-trained on masked language modeling."),
        Document(id="doc3", content="GPT models are autoregressive transformers trained for next-token prediction."),
    ]
    vector_store.add_documents(docs)

    # Build knowledge graph
    kg.add_entity(Entity(id="transformers", name="Transformers", entity_type="technology"))
    kg.add_entity(Entity(id="bert", name="BERT", entity_type="model"))
    kg.add_entity(Entity(id="gpt", name="GPT", entity_type="model"))
    kg.add_entity(Entity(id="attention", name="Self-Attention", entity_type="concept"))
    kg.add_relation(Relation(source_id="bert", target_id="transformers", relation_type="based_on"))
    kg.add_relation(Relation(source_id="gpt", target_id="transformers", relation_type="based_on"))
    kg.add_relation(Relation(source_id="transformers", target_id="attention", relation_type="uses"))

    # Query
    retriever = HybridRetriever(vector_store, kg)
    generator = RAGGenerator(retriever)

    query = "How are BERT and GPT related to Transformers?"
    print(f"Query: {query}\n")

    result = await generator.generate(query, use_multi_hop=True)
    print(f"Answer: {result.text}\n")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Citations: {len(result.citations)}")
    print(f"Hallucination flags: {result.hallucination_flags}")


if __name__ == "__main__":
    asyncio.run(main())
