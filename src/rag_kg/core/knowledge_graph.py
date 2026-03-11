"""Knowledge graph manager using Neo4j for entity-relation storage."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class Entity(BaseModel):
    id: str
    name: str
    entity_type: str
    properties: dict[str, Any] = {}
    source_doc: str = ""


class Relation(BaseModel):
    source_id: str
    target_id: str
    relation_type: str
    weight: float = 1.0
    properties: dict[str, Any] = {}


@dataclass
class SubgraphResult:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    paths: list[list[str]] = field(default_factory=list)


class KnowledgeGraphManager:
    """Manage a knowledge graph for entity-relation based retrieval."""

    def __init__(self, neo4j_uri: str | None = None, neo4j_auth: tuple[str, str] | None = None):
        self._neo4j_uri = neo4j_uri
        self._neo4j_auth = neo4j_auth
        self._graph = nx.DiGraph()
        self._entities: dict[str, Entity] = {}

    def add_entity(self, entity: Entity) -> None:
        """Add an entity to the knowledge graph."""
        self._entities[entity.id] = entity
        self._graph.add_node(entity.id, **{"name": entity.name, "type": entity.entity_type, **entity.properties})

    def add_relation(self, relation: Relation) -> None:
        """Add a relation between two entities."""
        self._graph.add_edge(
            relation.source_id, relation.target_id,
            relation_type=relation.relation_type,
            weight=relation.weight,
            **relation.properties,
        )

    def get_entity(self, entity_id: str) -> Entity | None:
        return self._entities.get(entity_id)

    def get_neighbors(self, entity_id: str, max_depth: int = 2) -> SubgraphResult:
        """Get neighboring entities up to a given depth."""
        result = SubgraphResult()
        if entity_id not in self._graph:
            return result

        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(entity_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_depth:
                continue
            visited.add(current)

            entity = self._entities.get(current)
            if entity:
                result.entities.append(entity)

            if depth < max_depth:
                for neighbor in self._graph.successors(current):
                    if neighbor not in visited:
                        queue.append((neighbor, depth + 1))
                        edge_data = self._graph[current][neighbor]
                        result.relations.append(Relation(
                            source_id=current, target_id=neighbor,
                            relation_type=edge_data.get("relation_type", "related"),
                            weight=edge_data.get("weight", 1.0),
                        ))

        return result

    def find_paths(self, source_id: str, target_id: str, max_length: int = 5) -> list[list[str]]:
        """Find all paths between two entities."""
        if source_id not in self._graph or target_id not in self._graph:
            return []
        try:
            paths = list(nx.all_simple_paths(self._graph, source_id, target_id, cutoff=max_length))
            return paths
        except nx.NetworkXError:
            return []

    def search_entities(self, query: str, entity_type: str | None = None, limit: int = 10) -> list[Entity]:
        """Search entities by name."""
        query_lower = query.lower()
        results: list[tuple[float, Entity]] = []

        for entity in self._entities.values():
            if entity_type and entity.entity_type != entity_type:
                continue
            name_lower = entity.name.lower()
            if query_lower in name_lower:
                score = len(query_lower) / len(name_lower) if name_lower else 0
                results.append((score, entity))

        results.sort(key=lambda x: x[0], reverse=True)
        return [entity for _, entity in results[:limit]]

    def get_subgraph(self, entity_ids: list[str]) -> SubgraphResult:
        """Extract a subgraph containing the specified entities and their connections."""
        result = SubgraphResult()
        entity_set = set(entity_ids)

        for eid in entity_ids:
            entity = self._entities.get(eid)
            if entity:
                result.entities.append(entity)

        for u, v, data in self._graph.edges(data=True):
            if u in entity_set and v in entity_set:
                result.relations.append(Relation(
                    source_id=u, target_id=v,
                    relation_type=data.get("relation_type", "related"),
                    weight=data.get("weight", 1.0),
                ))
        return result

    def get_stats(self) -> dict[str, Any]:
        return {
            "entities": len(self._entities),
            "relations": self._graph.number_of_edges(),
            "entity_types": list(set(e.entity_type for e in self._entities.values())),
            "connected_components": nx.number_weakly_connected_components(self._graph),
        }
