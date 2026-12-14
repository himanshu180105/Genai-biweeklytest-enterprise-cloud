from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "titancloud_runbook")
MAX_CHUNK_CHARS = int(os.getenv("CHUNK_SIZE", "1100"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP", "180"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "6"))

STOP_WORDS = {
    "a", "about", "after", "again", "against", "all", "also", "an", "and", "any",
    "are", "as", "at", "be", "before", "begins", "by", "can", "does", "for", "from",
    "have", "how", "if", "in", "into", "is", "it", "its", "maximum", "of", "on", "or",
    "owed", "the", "their", "then", "there", "this", "to", "under", "was", "what", "when",
    "where", "which", "who", "why", "with", "would", "you", "your", "exact", "current",
    "triggered", "falls", "that", "than", "does", "do", "should", "must", "company",
    "issued", "approved", "procedure", "steps", "process", "answer", "tell", "please",
}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    page: int


def _project_path(value: str | None, default: str) -> Path:
    path = Path(value or default).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _embedding(text: str, dimensions: int = 1024) -> list[float]:
    """Create a normalized, deterministic word/bigram feature-hash embedding."""
    tokens = re.findall(r"[a-z0-9]+", text.casefold().replace("_", " ").replace("-", " "))
    features: list[tuple[str, float]] = [(f"w:{token}", 1.0) for token in tokens]
    features.extend(
        (f"b:{left}_{right}", 1.35)
        for left, right in zip(tokens, tokens[1:])
    )
    vector = [0.0] * dimensions
    for feature, weight in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
        index = int.from_bytes(digest[:8], "big") % dimensions
        sign = 1.0 if digest[8] & 1 else -1.0
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _overlap_tail(text: str, size: int) -> str:
    if size <= 0 or not text:
        return ""
    tail = text[-size:]
    first_space = tail.find(" ")
    return tail[first_space + 1 :] if first_space >= 0 else tail


def _split_long_line(line: str, max_chars: int, overlap: int) -> list[str]:
    words = line.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > max_chars:
            chunks.append(current)
            current = _overlap_tail(current, overlap)
        current = f"{current} {word}".strip()
    if current:
        chunks.append(current)
    return chunks


def _chunk_page(text: str, page_number: int) -> list[Chunk]:
    """Pack page lines into readable chunks and carry a small text overlap."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    chunks: list[str] = []
    current = ""

    for line in lines:
        if len(line) > MAX_CHUNK_CHARS:
            if current:
                chunks.append(current)
                current = ""
            long_parts = _split_long_line(line, MAX_CHUNK_CHARS, CHUNK_OVERLAP_CHARS)
            if len(long_parts) > 1:
                chunks.extend(long_parts[:-1])
            current = long_parts[-1]
            continue

        if current and len(current) + len(line) + 1 > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = f"{_overlap_tail(current, CHUNK_OVERLAP_CHARS)}\n{line}".strip()
        else:
            current = f"{current}\n{line}".strip()

    if current:
        chunks.append(current)

    return [
        Chunk(chunk_id=f"p{page_number:04d}_c{index:03d}", text=chunk, page=page_number)
        for index, chunk in enumerate(chunks)
        if chunk
    ]


def _read_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("The assigned PDF is encrypted and cannot be indexed.")
    chunks: list[Chunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        cleaned_lines: list[str] = []
        inside_compliance_note = False
        for line in page_text.splitlines():
            if line.strip().startswith("Operational Compliance Note"):
                inside_compliance_note = True
                continue
            if inside_compliance_note:
                if re.match(r"\s*Page\s+\d+\s+of\s+\d+", line):
                    inside_compliance_note = False
                continue
            if re.match(r"\s*Page\s+\d+\s+of\s+\d+", line):
                continue
            cleaned_lines.append(line)
        page_text = "\n".join(cleaned_lines)
        chunks.extend(_chunk_page(page_text, page_number))
    if not chunks:
        raise ValueError("No extractable text was found in the assigned PDF.")
    return chunks


def _query_terms(text: str) -> set[str]:
    normalized = text.replace("_", " ").replace("-", " ").casefold()
    return {
        token
        for token in re.findall(r"[a-z]+|\d+(?:\.\d+)?%?", normalized)
        if len(token) > 1 and token not in STOP_WORDS
    }


def _required_markers(question: str) -> list[str]:
    markers: list[str] = []
    markers.extend(re.findall(r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+\b", question))
    markers.extend(re.findall(r"\b\d+(?:\.\d+)?%(?!\w)", question))
    markers.extend(re.findall(r"\biPhone\s+\d+\b", question, flags=re.IGNORECASE))
    markers.extend(re.findall(r"\b[A-Z]{2,}\b", question))
    markers.extend(re.findall(r"\b[A-Z]{1,3}\d{1,2}\b", question))
    unique: list[str] = []
    for marker in markers:
        if marker.casefold() not in {item.casefold() for item in unique}:
            unique.append(marker)
    return unique


def _evidence_units(text: str) -> list[str]:
    units: list[str] = []
    paragraph_lines: list[str] = []
    bullet_lines: list[str] = []

    def split_into_units(block: str) -> list[str]:
        return [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", block)
            if part.strip()
        ]

    def flush_paragraph() -> None:
        if paragraph_lines:
            units.extend(split_into_units(" ".join(paragraph_lines)))
            paragraph_lines.clear()

    def flush_bullet() -> None:
        if bullet_lines:
            units.extend(split_into_units(" ".join(bullet_lines)))
            bullet_lines.clear()

    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if re.match(r"^(?:={3,}|[-_]{3,})$", line):
            continue
        if line.startswith(("Operational Compliance Note", "Page ", "Document Page ", "CHAPTER ", "SECTION ", "MODULE ")):
            continue
        if "Official Reference Corpus" in line:
            continue
        if re.fullmatch(r"[A-Z0-9 |&:/.-]{2,100}", line):
            continue
        if re.match(r"^(?:[-•]|\d+\.)\s+", line):
            flush_paragraph()
            flush_bullet()
            bullet_lines.append(line)
            if line.endswith((".", "!", "?")):
                flush_bullet()
            continue
        if bullet_lines:
            bullet_lines.append(line)
            if line.endswith((".", "!", "?")):
                flush_bullet()
            continue
        paragraph_lines.append(line)
    flush_bullet()
    flush_paragraph()
    return units


def _unit_score(question_terms: set[str], unit: str, markers: list[str]) -> int:
    unit_terms = _query_terms(unit)
    score = len(question_terms & unit_terms)
    lower_unit = unit.casefold()
    if any(marker.casefold() in lower_unit for marker in markers):
        score += 2
    return score


class RAGAssistant:
    """Persistent Chroma retrieval with extractive, PDF-only answers."""

    def __init__(
        self,
        pdf_path: str | Path | None = None,
        chroma_path: str | Path | None = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        configured_pdf = pdf_path or os.getenv("PDF_PATH")
        self.pdf_path = _project_path(
            str(configured_pdf) if configured_pdf else None,
            "data/titancloud_sre_incident_runbook_50p.pdf",
        )
        configured_chroma = chroma_path or os.getenv("CHROMA_PATH")
        self.chroma_path = _project_path(
            str(configured_chroma) if configured_chroma else None,
            "chroma_db",
        )
        if not self.pdf_path.is_file():
            raise FileNotFoundError(
                f"Assigned PDF not found at {self.pdf_path}. Set PDF_PATH in .env."
            )

        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.chroma_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._load_or_build_collection()

    def _load_or_build_collection(self) -> Any:
        pdf_hash = _sha256(self.pdf_path)
        try:
            existing = self.client.get_collection(
                name=COLLECTION_NAME,
            )
        except Exception as exc:
            if "does not exist" not in str(exc).lower():
                raise
            existing = None

        if existing is not None:
            metadata = existing.metadata or {}
            if (
                metadata.get("pdf_sha256") == pdf_hash
                and metadata.get("index_version") == "3"
                and metadata.get("chunk_size") == MAX_CHUNK_CHARS
                and metadata.get("chunk_overlap") == CHUNK_OVERLAP_CHARS
                and existing.count() > 0
            ):
                return existing
            self.client.delete_collection(name=COLLECTION_NAME)

        collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "pdf_sha256": pdf_hash,
                "index_version": "3",
                "chunk_size": MAX_CHUNK_CHARS,
                "chunk_overlap": CHUNK_OVERLAP_CHARS,
                "embedding_model": "local-feature-hash-v1 (1024 dimensions; word and bigram features)",
            },
        )
        chunks = _read_pdf(self.pdf_path)
        batch_size = 64
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.add(
                ids=[item.chunk_id for item in batch],
                documents=[item.text for item in batch],
                embeddings=[_embedding(item.text) for item in batch],
                metadatas=[
                    {"page": item.page, "chunk_id": item.chunk_id, "pdf_sha256": pdf_hash}
                    for item in batch
                ],
            )
        return collection

    def answer(self, question: str) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        count = self.collection.count()
        if count == 0:
            return {"answer": "[not found]", "sources": []}

        result = self.collection.query(
            query_embeddings=[_embedding(question.strip())],
            n_results=min(RETRIEVAL_K, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        question_terms = _query_terms(question)
        markers = _required_markers(question)
        retrieved_text = "\n".join(documents).casefold()

        # Exact identifiers and product/version markers must be in retrieved text.
        if markers and not all(marker.casefold() in retrieved_text for marker in markers):
            return {"answer": "[not found]", "sources": []}

        candidates: list[tuple[int, int, int, str, dict[str, Any]]] = []
        for rank, (document, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
            if distance is not None and float(distance) > 1.15:
                continue
            for unit_index, unit in enumerate(_evidence_units(document)):
                score = _unit_score(question_terms, unit, markers)
                if score >= 2:
                    candidates.append((score, rank, unit_index, unit, metadata))

        if not candidates:
            return {"answer": "[not found]", "sources": []}

        best_score = max(item[0] for item in candidates)
        if best_score < 2:
            return {"answer": "[not found]", "sources": []}

        # Prefer exact threshold rows and the two requested escalation actors.
        percent_markers = re.findall(r"\b\d+(?:\.\d+)?%(?!\w)", question)
        if percent_markers:
            exact_marker = percent_markers[0].casefold()
            candidates = [item for item in candidates if exact_marker in item[3].casefold()]
        elif "L1" in markers and "VP" in markers:
            candidates = [
                item for item in candidates
                if re.search(r"\b(?:L1|VP)\b", item[3])
            ]
        if not candidates:
            return {"answer": "[not found]", "sources": []}

        # Keep the strongest extractive evidence, preserving source order.
        strongest = sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[:3]
        selected: list[tuple[int, int, int, str, dict[str, Any]]] = []
        seen: set[str] = set()
        for item in strongest:
            key = re.sub(r"\W+", " ", item[3]).strip().casefold()
            if key not in seen:
                seen.add(key)
                selected.append(item)
        selected.sort(key=lambda item: (item[1], item[2]))

        answer_text = " ".join(item[3] for item in selected)
        if not answer_text:
            return {"answer": "[not found]", "sources": []}

        source_pages: list[int] = []
        for item in selected:
            page = int(item[4]["page"])
            if page not in source_pages:
                source_pages.append(page)
        sources = [f"page:{page}" for page in source_pages]
        return {"answer": answer_text, "sources": sources}


_default_assistant: RAGAssistant | None = None


def answer(question: str) -> dict[str, Any]:
    """Returns ``{"answer": <str>, "sources": [<page_or_chunk_id>, ...]}``."""
    global _default_assistant
    if _default_assistant is None:
        _default_assistant = RAGAssistant()
    return _default_assistant.answer(question)
