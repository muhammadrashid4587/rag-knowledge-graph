"""Query decomposition agent for complex questions."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import anthropic

logger = logging.getLogger(__name__)


@dataclass
class DecomposedQuery:
    original: str
    sub_queries: list[str] = field(default_factory=list)
    strategy: str = "parallel"
    reasoning: str = ""


class QueryAgent:
    """Decompose complex queries into sub-queries for better retrieval."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = anthropic.AsyncAnthropic()

    async def decompose(self, query: str) -> DecomposedQuery:
        """Break a complex query into targeted sub-queries."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=(
                "Decompose the query into simpler sub-queries that can be answered independently. "
                "Return JSON: {\"sub_queries\": [\"q1\", \"q2\"], \"strategy\": \"parallel|sequential\", \"reasoning\": \"why\"}"
            ),
            messages=[{"role": "user", "content": f"Decompose: {query}"}],
        )

        text = response.content[0].text
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            data = json.loads(text[start:end])
            return DecomposedQuery(
                original=query,
                sub_queries=data.get("sub_queries", [query]),
                strategy=data.get("strategy", "parallel"),
                reasoning=data.get("reasoning", ""),
            )
        except (ValueError, json.JSONDecodeError):
            return DecomposedQuery(original=query, sub_queries=[query])

    async def reformulate(self, query: str, context: str = "") -> str:
        """Reformulate a query for better retrieval."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=256,
            system="Reformulate the query to be more specific and searchable. Return only the reformulated query.",
            messages=[{"role": "user", "content": f"Query: {query}\nContext: {context}"}],
        )
        return response.content[0].text.strip()
