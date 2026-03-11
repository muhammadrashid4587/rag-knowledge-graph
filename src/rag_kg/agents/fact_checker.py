"""Fact-checking agent that verifies generated answers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import anthropic

logger = logging.getLogger(__name__)


@dataclass
class FactCheckResult:
    claim: str
    supported: bool
    evidence: str = ""
    confidence: float = 0.0


@dataclass
class FactCheckReport:
    results: list[FactCheckResult] = field(default_factory=list)
    overall_accuracy: float = 0.0
    summary: str = ""


class FactCheckerAgent:
    """Verify generated answers against source documents."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = anthropic.AsyncAnthropic()

    async def check(self, answer: str, sources: list[str]) -> FactCheckReport:
        """Fact-check an answer against source documents."""
        claims = await self._extract_claims(answer)
        source_text = "\n---\n".join(sources)

        results: list[FactCheckResult] = []
        for claim in claims:
            result = await self._verify_claim(claim, source_text)
            results.append(result)

        supported_count = sum(1 for r in results if r.supported)
        total = len(results) or 1

        return FactCheckReport(
            results=results,
            overall_accuracy=supported_count / total,
            summary=f"{supported_count}/{total} claims verified",
        )

    async def _extract_claims(self, answer: str) -> list[str]:
        """Extract individual factual claims from an answer."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system="Extract individual factual claims from the text. Return one claim per line.",
            messages=[{"role": "user", "content": f"Extract claims:\n{answer}"}],
        )
        return [line.strip() for line in response.content[0].text.split("\n") if line.strip()]

    async def _verify_claim(self, claim: str, sources: str) -> FactCheckResult:
        """Verify a single claim against sources."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=512,
            system=(
                "Verify if the claim is supported by the sources. "
                "Reply with SUPPORTED or UNSUPPORTED, followed by the relevant evidence."
            ),
            messages=[
                {"role": "user", "content": f"Claim: {claim}\n\nSources:\n{sources}"},
            ],
        )
        text = response.content[0].text
        supported = text.strip().upper().startswith("SUPPORTED")
        return FactCheckResult(
            claim=claim,
            supported=supported,
            evidence=text,
            confidence=0.9 if supported else 0.3,
        )
