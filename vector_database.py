"""PDF ingestion, chunking and per-user document storage.

Vercel-friendly design:

* PDF text is extracted with ``pypdf`` (pure Python, no system packages).
* Chunks are embedded through the Gemini embeddings REST API (multilingual,
  no local torch model to ship or download).
* Documents live in a private Vercel Blob store::

      v1/users/<user_id>/docs.json
      v1/users/<user_id>/docs/<doc_id>.chunks.json   # text + metadata + vectors

Every read and write takes a ``user_id``; blob pathnames are built only from
validated ids, so one account can never reach another account's documents.
Each document keeps its own chunk blob, which makes deletion safe and search
scoped.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env.local")
load_dotenv(_BASE_DIR / ".env")

import storage  # noqa: E402
from language import DEFAULT_LANGUAGE, detect_language  # noqa: E402

EMBEDDING_MODEL_NAME = os.getenv(
    "LEGAL_DECODE_EMBEDDING_MODEL",
    "gemini-embedding-001",
)
EMBEDDING_DIM = int(os.getenv("LEGAL_DECODE_EMBEDDING_DIM", "768"))
EMBED_BATCH_SIZE = int(os.getenv("LEGAL_DECODE_EMBED_BATCH", "50"))
GEMINI_API_BASE = os.getenv(
    "GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"
).rstrip("/")
CHUNK_SIZE = int(os.getenv("LEGAL_DECODE_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("LEGAL_DECODE_CHUNK_OVERLAP", "200"))
PARSER_VERSION = 5  # bump when chunking/parsing logic changes
MAX_UPLOAD_MB = int(os.getenv("LEGAL_DECODE_MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Heading words in English, Hindi and Bengali.  "Schedule" is often used as
# "अनुसूची" / "তফসিল" in Indian legal translations.
HEADING_WORDS = (
    "article", "section", "clause", "chapter", "part", "schedule",
    "धारा", "अनुच्छेद", "खंड", "अध्याय", "भाग", "अनुसूची",
    "ধারা", "অনুচ্ছেদ", "দফা", "অধ্যায়", "অংশ", "তফসিল",
)
_NUMERAL_CHARS = "0-9IVXLCDM\u0966-\u096F\u09E6-\u09EF"

LEGAL_SEPARATORS: list[str] = []
for _word in HEADING_WORDS:
    LEGAL_SEPARATORS.extend(
        [
            f"\n\n{_word.upper()} ",
            f"\n\n{_word.title()} ",
            f"\n{_word.upper()} ",
            f"\n{_word.title()} ",
        ]
    )
LEGAL_SEPARATORS.extend(["\n\n", "\n", ". ", " ", ""])

_DOC_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
_USER_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_HEADING_RE = re.compile(
    r"(?im)^(?P<heading>(?:" + "|".join(re.escape(word) for word in HEADING_WORDS) + r")"
    r"\s+[" + _NUMERAL_CHARS + r"]+[^\n]{0,90})\s*$"
)
_HEADING_START_RE = re.compile(
    r"^(?:" + "|".join(re.escape(word) for word in HEADING_WORDS) + r")\b", re.I
)

_embedding_model: "GeminiEmbeddings | None" = None


class ScannedPdfError(ValueError):
    """Raised when a PDF has no extractable text (likely a scan)."""


class DocumentNotFoundError(FileNotFoundError):
    """Raised when a requested document does not exist."""


class EmbeddingUnavailableError(RuntimeError):
    """Raised when the embeddings service cannot be reached or configured."""


@dataclass
class Document:
    """Minimal page/chunk document (replaces langchain_core.documents.Document)."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Multilingual embeddings (Gemini REST API, no local model)
# ---------------------------------------------------------------------------
def _normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(value) * float(value) for value in vector))
    if not norm:
        return [float(value) for value in vector]
    return [float(value) / norm for value in vector]


def _parse_json_response(raw: bytes) -> dict:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise EmbeddingUnavailableError(
            "The embedding service returned an unreadable response."
        ) from exc
    if not isinstance(payload, dict):
        raise EmbeddingUnavailableError(
            "The embedding service returned an unexpected response."
        )
    return payload


class GeminiEmbeddings:
    """Gemini embeddings with RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY task types."""

    def __init__(
        self,
        api_key: str,
        model_name: str = EMBEDDING_MODEL_NAME,
        dimension: int = EMBEDDING_DIM,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.dimension = dimension

    def _post(self, path: str, payload: dict, timeout: int = 90) -> dict:
        if not self.api_key:
            raise EmbeddingUnavailableError(
                "Embeddings are not configured. Set GEMINI_API_KEY in the "
                "project environment."
            )
        url = f"{GEMINI_API_BASE}/{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
                "User-Agent": "LegalDecode/1.0",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return _parse_json_response(response.read())
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    detail = ""
                last_error = EmbeddingUnavailableError(
                    "The embedding service rejected the request "
                    f"(HTTP {exc.code}). Check GEMINI_API_KEY and the embedding "
                    f"model name ({self.model_name}). {detail}".strip()
                )
                if exc.code in {429, 500, 503} and attempt == 0:
                    time.sleep(1.5)
                    continue
                raise last_error from exc
            except Exception as exc:
                last_error = EmbeddingUnavailableError(
                    "Could not reach the embedding service. Check the server's "
                    "network connection and try again."
                )
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise last_error from exc
        raise last_error or EmbeddingUnavailableError("Embedding request failed.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), max(1, EMBED_BATCH_SIZE)):
            batch = texts[start : start + max(1, EMBED_BATCH_SIZE)]
            requests = [
                {
                    "model": f"models/{self.model_name}",
                    "content": {"parts": [{"text": str(text)}]},
                    "taskType": "RETRIEVAL_DOCUMENT",
                    "outputDimensionality": self.dimension,
                }
                for text in batch
            ]
            payload = self._post(
                f"models/{self.model_name}:batchEmbedContents",
                {"requests": requests},
            )
            embeddings = payload.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise EmbeddingUnavailableError(
                    "The embedding service returned an unexpected number of vectors."
                )
            for item in embeddings:
                values = item.get("values") if isinstance(item, dict) else None
                if not isinstance(values, list) or not values:
                    raise EmbeddingUnavailableError(
                        "The embedding service returned an empty vector."
                    )
                vectors.append(_normalize(values))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        payload = self._post(
            f"models/{self.model_name}:embedContent",
            {
                "model": f"models/{self.model_name}",
                "content": {"parts": [{"text": str(text)}]},
                "taskType": "RETRIEVAL_QUERY",
                "outputDimensionality": self.dimension,
            },
        )
        embedding = payload.get("embedding")
        values = embedding.get("values") if isinstance(embedding, dict) else None
        if not isinstance(values, list) or not values:
            raise EmbeddingUnavailableError(
                "The embedding service returned an empty query vector."
            )
        return _normalize(values)


def get_embedding_model() -> GeminiEmbeddings:
    """Return a process-wide embeddings client (uses GEMINI_API_KEY)."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = GeminiEmbeddings(os.getenv("GEMINI_API_KEY", "").strip())
    return _embedding_model


# ---------------------------------------------------------------------------
# Ids and blob pathnames
# ---------------------------------------------------------------------------
def _validate_user_id(user_id: str) -> str:
    user_id = str(user_id).strip()
    if not _USER_ID_RE.match(user_id):
        raise ValueError("Invalid user id.")
    return user_id


def _validate_doc_id(doc_id: str) -> str:
    doc_id = str(doc_id).strip()
    if not _DOC_ID_RE.match(doc_id):
        raise ValueError(f"Invalid document id: {doc_id!r}")
    return doc_id


def docs_key(user_id: str) -> str:
    return f"v1/users/{_validate_user_id(user_id)}/docs.json"


def chunks_key(user_id: str, doc_id: str) -> str:
    return f"v1/users/{_validate_user_id(user_id)}/docs/{_validate_doc_id(doc_id)}.chunks.json"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _section_hint(text: str) -> str:
    """Best-effort heading detection used for nicer source citations."""
    for line in text.splitlines()[:8]:
        line = line.strip()
        if not line or len(line) > 140:
            continue
        if line.isupper() and len(line) > 3:
            return line
        if _HEADING_START_RE.match(line):
            return line
    return ""


def _legal_sections(text: str) -> list[tuple[str, str]]:
    """Split a page at Article/Section/Clause headings (English and Indic)."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((match.group("heading").strip(), body))
    return sections


# ---------------------------------------------------------------------------
# Recursive character splitter (dependency-free replacement for LangChain)
# ---------------------------------------------------------------------------
def _split_keeping_separator(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    parts = re.split(f"({re.escape(separator)})", text)
    splits: list[str] = []
    for index in range(0, len(parts), 2):
        chunk = parts[index]
        sep = parts[index + 1] if index + 1 < len(parts) else ""
        piece = chunk + sep
        if piece:
            splits.append(piece)
    return splits


def _merge_splits(splits: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    merged: list[str] = []
    current: list[str] = []
    total = 0

    for split in splits:
        length = len(split)
        if current and total + length > chunk_size:
            document = "".join(current).strip()
            if document:
                merged.append(document)
            while current and total > chunk_overlap:
                total -= len(current[0])
                current.pop(0)
            while current and total + length > chunk_size:
                total -= len(current[0])
                current.pop(0)
        current.append(split)
        total += length

    if current:
        document = "".join(current).strip()
        if document:
            merged.append(document)
    return merged


def _split_text(
    text: str,
    separators: Sequence[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separator = separators[-1]
    remaining: Sequence[str] = []
    for index, candidate in enumerate(separators):
        if candidate == "":
            separator = ""
            remaining = []
            break
        if candidate in text:
            separator = candidate
            remaining = separators[index + 1 :]
            break

    final: list[str] = []
    good: list[str] = []
    for split in _split_keeping_separator(text, separator):
        if len(split) <= chunk_size:
            good.append(split)
            continue
        if good:
            final.extend(_merge_splits(good, chunk_size, chunk_overlap))
            good = []
        if remaining:
            final.extend(_split_text(split, remaining, chunk_size, chunk_overlap))
        else:
            final.append(split)

    if good:
        final.extend(_merge_splits(good, chunk_size, chunk_overlap))
    return [chunk for chunk in final if chunk]


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def load_pdf(data: bytes) -> list[Document]:
    """Extract text page by page, with 1-based page metadata."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise ValueError("Password-protected PDFs are not supported.")
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                ) from exc
        pages = list(reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The uploaded file could not be read as a PDF.") from exc

    documents: list[Document] = []
    for index, page in enumerate(pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = _clean_text(text)
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"page": index + 1},
                )
            )

    total_chars = sum(len(document.page_content) for document in documents)
    if total_chars < 30:
        raise ScannedPdfError(
            "No selectable text was found in this PDF. It is probably a scan. "
            "Run OCR first (for example with Tesseract with the Hindi/Bengali "
            "language packs) or upload a text-based PDF."
        )
    return documents


def create_chunks(
    documents: list[Document],
    doc_id: str,
    doc_name: str,
    language: str = DEFAULT_LANGUAGE,
) -> list[Document]:
    """Split pages at legal headings, then into overlapping chunks."""
    chunks: list[Document] = []
    for document in documents:
        for section_title, section_text in _legal_sections(document.page_content):
            pieces = _split_text(
                section_text, LEGAL_SEPARATORS, CHUNK_SIZE, CHUNK_OVERLAP
            )
            for piece in pieces:
                text = _clean_text(piece)
                if len(text) < 20:
                    continue
                metadata = {
                    **document.metadata,
                    "section": section_title or _section_hint(text),
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "language": language,
                    "chunk_id": f"{doc_id}-{len(chunks):05d}",
                    "chunk_index": len(chunks),
                }
                chunks.append(Document(page_content=text, metadata=metadata))
    return chunks


def _display_name(filename: str) -> str:
    name = Path(str(filename or "").replace("\\", "/")).name.strip()
    return name[:180] or "document.pdf"


def _meta_matches_settings(meta: dict[str, Any]) -> bool:
    try:
        return (
            meta.get("embedding_model") == EMBEDDING_MODEL_NAME
            and int(meta.get("embedding_dim", -1)) == EMBEDDING_DIM
            and int(meta.get("chunk_size", -1)) == CHUNK_SIZE
            and int(meta.get("chunk_overlap", -1)) == CHUNK_OVERLAP
            and int(meta.get("parser_version", -1)) == PARSER_VERSION
        )
    except (TypeError, ValueError):
        return False


def _load_docs(user_id: str) -> list[dict[str, Any]]:
    payload = storage.get_json(docs_key(user_id)) or {}
    documents = payload.get("documents")
    if not isinstance(documents, list):
        return []
    return [item for item in documents if isinstance(item, dict)]


def _save_docs(user_id: str, documents: list[dict[str, Any]]) -> None:
    storage.put_json(docs_key(user_id), {"documents": documents})


def index_uploaded_pdf(
    user_id: str, filename: str, data: bytes
) -> tuple[dict[str, Any], bool]:
    """Validate, chunk and embed an uploaded PDF for a user.

    Returns ``(metadata, was_newly_indexed)``.  An existing index with matching
    settings is reused.
    """
    user_id = _validate_user_id(user_id)
    raw = bytes(data or b"")
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File is larger than the {MAX_UPLOAD_MB} MB limit.")
    if b"%PDF" not in raw[:1024]:
        raise ValueError("The uploaded file is not a valid PDF.")

    doc_name = _display_name(filename)
    if not doc_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")
    doc_id = hashlib.sha256(raw).hexdigest()[:16]

    stored_docs = _load_docs(user_id)
    existing = next(
        (item for item in stored_docs if item.get("doc_id") == doc_id), None
    )
    if existing and _meta_matches_settings(existing):
        if storage.get_store().get_bytes(chunks_key(user_id, doc_id)) is not None:
            return existing, False

    documents = load_pdf(raw)
    language = detect_language(" ".join(d.page_content for d in documents))
    chunks = create_chunks(documents, doc_id, doc_name, language)
    if not chunks:
        raise ValueError("No usable text chunks could be created from this PDF.")

    vectors = get_embedding_model().embed_documents(
        [chunk.page_content for chunk in chunks]
    )
    if len(vectors) != len(chunks):
        raise EmbeddingUnavailableError(
            "The embedding service returned an unexpected number of vectors."
        )

    records = [
        {
            "page_content": chunk.page_content,
            "metadata": chunk.metadata,
            "embedding": [round(float(value), 6) for value in vector],
        }
        for chunk, vector in zip(chunks, vectors)
    ]
    storage.put_json(
        chunks_key(user_id, doc_id),
        {
            "doc_id": doc_id,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "embedding_dim": EMBEDDING_DIM,
            "chunks": records,
        },
    )

    meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "pages": len(documents),
        "chunks": len(chunks),
        "language": language,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "parser_version": PARSER_VERSION,
    }
    remaining = [item for item in stored_docs if item.get("doc_id") != doc_id]
    remaining.append(meta)
    _save_docs(user_id, remaining)
    return meta, True


# ---------------------------------------------------------------------------
# Read / manage
# ---------------------------------------------------------------------------
def list_documents(user_id: str) -> list[dict[str, Any]]:
    """Return metadata for all usable documents in a user's vault, newest first."""
    try:
        user_id = _validate_user_id(user_id)
    except ValueError:
        return []
    documents: list[dict[str, Any]] = []
    for meta in _load_docs(user_id):
        doc_id = str(meta.get("doc_id", ""))
        if not _DOC_ID_RE.match(doc_id):
            continue
        if not _meta_matches_settings(meta):
            continue
        documents.append(meta)
    documents.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return documents


def get_document(user_id: str, doc_id: str) -> dict[str, Any] | None:
    try:
        user_id = _validate_user_id(user_id)
        doc_id = _validate_doc_id(doc_id)
    except ValueError:
        return None
    for meta in _load_docs(user_id):
        if str(meta.get("doc_id", "")) == doc_id:
            return meta
    return None


def get_stats(user_id: str, doc_ids: list[str] | None = None) -> dict[str, int]:
    selected = set(doc_ids) if doc_ids is not None else None
    docs = [
        doc
        for doc in list_documents(user_id)
        if selected is None or doc.get("doc_id") in selected
    ]
    return {
        "documents": len(docs),
        "chunks": sum(int(doc.get("chunks", 0)) for doc in docs),
        "pages": sum(int(doc.get("pages", 0)) for doc in docs),
    }


def count_documents(user_id: str) -> int:
    return len(list_documents(user_id))


def load_chunk_records(user_id: str, doc_id: str) -> list[dict[str, Any]]:
    """Load stored chunks (text, metadata, embedding) for one document."""
    try:
        key = chunks_key(user_id, doc_id)
    except ValueError:
        return []
    payload = storage.get_json(key)
    if not payload:
        return []
    chunks = payload.get("chunks")
    if not isinstance(chunks, list):
        return []
    records: list[dict[str, Any]] = []
    for record in chunks:
        if not isinstance(record, dict):
            continue
        content = record.get("page_content")
        if not isinstance(content, str) or not content:
            continue
        metadata = record.get("metadata")
        embedding = record.get("embedding")
        records.append(
            {
                "page_content": content,
                "metadata": metadata if isinstance(metadata, dict) else {},
                "embedding": embedding if isinstance(embedding, list) else [],
            }
        )
    return records


def load_chunks(user_id: str, doc_id: str) -> list[Document]:
    """Load the persisted chunks used for lexical (BM25) retrieval."""
    return [
        Document(page_content=record["page_content"], metadata=record["metadata"])
        for record in load_chunk_records(user_id, doc_id)
    ]


def delete_document(user_id: str, doc_id: str) -> bool:
    """Remove a document's chunks and library entry from the user's vault."""
    user_id = _validate_user_id(user_id)
    doc_id = _validate_doc_id(doc_id)
    stored_docs = _load_docs(user_id)
    if not any(str(item.get("doc_id", "")) == doc_id for item in stored_docs):
        return False
    storage.get_store().delete([chunks_key(user_id, doc_id)])
    remaining = [
        item for item in stored_docs if str(item.get("doc_id", "")) != doc_id
    ]
    _save_docs(user_id, remaining)
    return True
