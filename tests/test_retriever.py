"""Tests for the retriever and knowledge graph."""

import pytest
from rag_kg.core.knowledge_graph import KnowledgeGraphManager, Entity, Relation
from rag_kg.core.retriever import HybridRetriever
from rag_kg.ingestion.parser import DocumentParser


class TestKnowledgeGraph:
    def test_add_entity(self):
        kg = KnowledgeGraphManager()
        entity = Entity(id="e1", name="Python", entity_type="technology")
        kg.add_entity(entity)
        assert kg.get_entity("e1") is not None

    def test_add_relation(self):
        kg = KnowledgeGraphManager()
        kg.add_entity(Entity(id="e1", name="Python", entity_type="technology"))
        kg.add_entity(Entity(id="e2", name="FastAPI", entity_type="technology"))
        kg.add_relation(Relation(source_id="e1", target_id="e2", relation_type="powers"))
        neighbors = kg.get_neighbors("e1", max_depth=1)
        assert len(neighbors.entities) == 2

    def test_search_entities(self):
        kg = KnowledgeGraphManager()
        kg.add_entity(Entity(id="e1", name="Machine Learning", entity_type="concept"))
        kg.add_entity(Entity(id="e2", name="Deep Learning", entity_type="concept"))
        results = kg.search_entities("Learning")
        assert len(results) == 2

    def test_find_paths(self):
        kg = KnowledgeGraphManager()
        kg.add_entity(Entity(id="a", name="A", entity_type="concept"))
        kg.add_entity(Entity(id="b", name="B", entity_type="concept"))
        kg.add_entity(Entity(id="c", name="C", entity_type="concept"))
        kg.add_relation(Relation(source_id="a", target_id="b", relation_type="r"))
        kg.add_relation(Relation(source_id="b", target_id="c", relation_type="r"))
        paths = kg.find_paths("a", "c")
        assert len(paths) >= 1


class TestDocumentParser:
    def test_chunk_text(self):
        parser = DocumentParser(chunk_size=10, chunk_overlap=2)
        chunks = parser.parse_text("word " * 30)
        assert len(chunks) >= 1

    def test_parse_markdown(self, tmp_path):
        md = tmp_path / "test.md"
        md.write_text("# Header\n\nSome content here.\n\n## Section 2\n\nMore content.")
        parser = DocumentParser()
        chunks = parser.parse_file(str(md))
        assert len(chunks) >= 1


class TestHybridRetriever:
    def test_entity_extraction(self):
        retriever = HybridRetriever()
        entities = retriever._extract_entities_from_query("What is Machine Learning used for in Healthcare?")
        assert "Machine Learning" in entities or "Healthcare" in entities
