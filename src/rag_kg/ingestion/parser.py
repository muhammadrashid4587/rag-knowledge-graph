"""Document parser supporting multiple formats with chunk optimization."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source_file: str = ""
    chunk_index: int = 0


class DocumentParser:
    """Parse documents into optimized chunks for retrieval."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_file(self, path: str) -> list[Chunk]:
        """Parse a file and return chunks."""
        file_path = Path(path)
        suffix = file_path.suffix.lower()

        if suffix == ".md":
            return self._parse_markdown(file_path)
        elif suffix == ".html":
            return self._parse_html(file_path)
        elif suffix in {".py", ".js", ".ts", ".go", ".rs", ".java"}:
            return self._parse_code(file_path)
        else:
            return self._parse_text(file_path)

    def parse_text(self, text: str, source: str = "inline") -> list[Chunk]:
        """Parse raw text into chunks."""
        return self._chunk_text(text, source)

    def _parse_markdown(self, path: Path) -> list[Chunk]:
        text = path.read_text()
        sections: list[tuple[str, str]] = []
        current_heading = ""
        current_content: list[str] = []

        for line in text.split("\n"):
            if line.startswith("#"):
                if current_content:
                    sections.append((current_heading, "\n".join(current_content)))
                current_heading = line.lstrip("#").strip()
                current_content = []
            else:
                current_content.append(line)

        if current_content:
            sections.append((current_heading, "\n".join(current_content)))

        chunks: list[Chunk] = []
        for i, (heading, content) in enumerate(sections):
            section_text = f"{heading}\n{content}" if heading else content
            section_chunks = self._chunk_text(section_text.strip(), str(path))
            for chunk in section_chunks:
                chunk.metadata["section"] = heading
            chunks.extend(section_chunks)
        return chunks

    def _parse_html(self, path: Path) -> list[Chunk]:
        text = path.read_text()
        import re
        clean = re.sub(r"<[^>]+>", " ", text)
        clean = re.sub(r"\s+", " ", clean).strip()
        return self._chunk_text(clean, str(path))

    def _parse_code(self, path: Path) -> list[Chunk]:
        text = path.read_text()
        chunks: list[Chunk] = []
        lines = text.split("\n")
        current_block: list[str] = []

        for line in lines:
            current_block.append(line)
            if len("\n".join(current_block)) >= self.chunk_size:
                chunk_text = "\n".join(current_block)
                chunk_id = hashlib.md5(chunk_text.encode()).hexdigest()[:12]
                chunks.append(Chunk(
                    id=chunk_id, content=chunk_text,
                    source_file=str(path),
                    metadata={"type": "code", "language": path.suffix[1:]},
                    chunk_index=len(chunks),
                ))
                overlap_lines = max(1, self.chunk_overlap // 40)
                current_block = current_block[-overlap_lines:]

        if current_block:
            chunk_text = "\n".join(current_block)
            chunk_id = hashlib.md5(chunk_text.encode()).hexdigest()[:12]
            chunks.append(Chunk(id=chunk_id, content=chunk_text, source_file=str(path), chunk_index=len(chunks)))
        return chunks

    def _parse_text(self, path: Path) -> list[Chunk]:
        return self._chunk_text(path.read_text(), str(path))

    def _chunk_text(self, text: str, source: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        words = text.split()
        i = 0

        while i < len(words):
            chunk_words = words[i : i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            chunk_id = hashlib.md5(chunk_text.encode()).hexdigest()[:12]
            chunks.append(Chunk(
                id=chunk_id, content=chunk_text,
                source_file=source, chunk_index=len(chunks),
            ))
            i += self.chunk_size - self.chunk_overlap

        return chunks
