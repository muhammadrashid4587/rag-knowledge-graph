"""NER + relation extraction pipeline to build knowledge graph from documents."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import anthropic

from rag_kg.core.knowledge_graph import Entity, Relation

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


class EntityExtractor:
    """Extract entities and relations from text using LLMs."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = anthropic.AsyncAnthropic()

    async def extract(self, text: str, source_doc: str = "") -> ExtractionResult:
        """Extract entities and relations from text."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=(
                "Extract entities and relationships from the text. Return JSON:\n"
                '{"entities": [{"id": "unique_id", "name": "...", "type": "person|org|concept|technology|event|location"}], '
                '"relations": [{"source": "entity_id", "target": "entity_id", "type": "relation_type"}]}\n'
                "Be thorough but precise. Only extract clearly stated relationships."
            ),
            messages=[{"role": "user", "content": f"Extract entities and relations:\n\n{text}"}],
        )

        return self._parse_extraction(response.content[0].text, source_doc)

    async def extract_batch(self, texts: list[tuple[str, str]]) -> ExtractionResult:
        """Extract from multiple texts and merge results."""
        import asyncio
        results = await asyncio.gather(*[self.extract(text, source) for text, source in texts])

        merged = ExtractionResult()
        seen_entities: set[str] = set()
        for result in results:
            for entity in result.entities:
                if entity.id not in seen_entities:
                    merged.entities.append(entity)
                    seen_entities.add(entity.id)
            merged.relations.extend(result.relations)
        return merged

    def _parse_extraction(self, text: str, source_doc: str) -> ExtractionResult:
        """Parse LLM output into entities and relations."""
        import json
        result = ExtractionResult()

        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            data = json.loads(text[start:end])
        except (ValueError, json.JSONDecodeError):
            logger.warning("Failed to parse extraction output")
            return result

        for e in data.get("entities", []):
            result.entities.append(Entity(
                id=e.get("id", e.get("name", "").lower().replace(" ", "_")),
                name=e.get("name", ""),
                entity_type=e.get("type", "concept"),
                source_doc=source_doc,
            ))

        for r in data.get("relations", []):
            result.relations.append(Relation(
                source_id=r.get("source", ""),
                target_id=r.get("target", ""),
                relation_type=r.get("type", "related"),
            ))

        return result
