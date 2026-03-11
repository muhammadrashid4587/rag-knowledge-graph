# RAG Knowledge Graph

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**RAG 2.0** — Advanced Retrieval-Augmented Generation with Knowledge Graphs, hybrid search, and multi-hop reasoning.

## Architecture

```
┌──────────────────────────────────────────────┐
│              Query Agent                     │
│  Query Decomposition → Sub-query Planning    │
├──────────────────────────────────────────────┤
│           Hybrid Retriever                   │
│  ┌─────────────┐    ┌───────────────────┐    │
│  │ Vector Store │    │ Knowledge Graph   │    │
│  │ (ChromaDB)  │    │    (Neo4j)        │    │
│  │ Dense+Sparse│    │ Entity+Relations  │    │
│  └─────────────┘    └───────────────────┘    │
├──────────────────────────────────────────────┤
│           RAG Generator                      │
│  Citation Tracking │ Hallucination Detection │
├──────────────────────────────────────────────┤
│  Fact Checker  │  Ingestion  │  FastAPI      │
└──────────────────────────────────────────────┘
```

## Features

- **Hybrid Retrieval** — Vector similarity + knowledge graph traversal
- **Knowledge Graph** — Auto-build entity-relation graphs from documents
- **Multi-Hop Reasoning** — Follow entity chains for complex queries
- **Hallucination Detection** — Verify answers against source documents
- **Citation Tracking** — Every claim linked to its source
- **Query Decomposition** — Break complex questions into sub-queries

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from rag_kg import HybridRetriever, RAGGenerator

retriever = HybridRetriever()
generator = RAGGenerator(retriever)

answer = await generator.generate("What are the key differences between transformers and RNNs?")
print(answer.text)
print(answer.citations)
```

## License

MIT
