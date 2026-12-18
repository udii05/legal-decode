"""PDF ingestion and per-user, per-document FAISS indexes.

Layout::

    data/users/<user_id>/pdfs/<doc_id>_<name>.pdf
    data/users/<user_id>/vectorstore/<doc_id>/
        meta.json
        chunks.jsonl
        db_faiss/index.faiss
        db_faiss/index.pkl

Every read and write takes a ``user_id`` and resolves paths beneath that user's
vault, so one account can never reach another account's documents.  Each
document keeps its own index (safe deletion, no cross-document overwrite).

Embeddings are multilingual (E5 family by default) so an English document can
be searched with a Hindi or Bengali query and vice versa.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from language import DEFAULT_LANGUAGE, detect_language

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("LAWBOT_DATA_DIR", str(BASE_DIR / "data")))

EMBEDDING_MODEL_NAME = os.getenv(
    "LAWBOT_EMBEDDING_MODEL",
    "intfloat/multilingual-e5-small",
)
CHUNK_SIZE = int(os.getenv("LAWBOT_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("LAWBOT_CHUNK_OVERLAP", "200"))
PARSER_VERSION = 4  # bump when chunking/parsing logic changes
MAX_UPLOAD_MB = int(os.getenv("LAWBOT_MAX_UPLOAD_MB", "50"))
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
for word in HEADING_WORDS:
    LEGAL_SEPARATORS.extend(
        [
            f"\n\n{word.upper()} ",
            f"\n\n{word.title()} ",
            f"\n{word.upper()} ",
            f"\n{word.title()} ",
        ]
    )
LEGAL_SEPARATORS.extend(["\n\n", "\n", ". ", " ", ""])

_DOC_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
_USER_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_HEADING_RE = re.compile(
    r"(?im)^(?P<heading>(?:" + "|".join(re.escape(word) for word in HEADING_WORDS) + r")"
    r"\s+[" + _NUMERAL_CHARS + r"]+[^\n]{0,90})\s*$"
)

_embedding_model: "MultilingualEmbeddings | None" = None


class ScannedPdfError(ValueError):
    """Raised when a PDF has no extractable text (likely a scan)."""


class DocumentNotFoundError(FileNotFoundError):
    """Raised when a requested document index does not exist."""


# ---------------------------------------------------------------------------
# Multilingual embeddings
# ---------------------------------------------------------------------------
class MultilingualEmbeddings(Embeddings):
    """Sentence-Transformers embeddings with E5 query/passage prefixes.

    E5 models expect ``query: `` and ``passage: `` prefixes; other models
    (e.g. bge-m3) do not.  The prefix is applied only for E5 checkpoints.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Any = None
        self._use_prefix = "e5" in model_name.lower()

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        prepared = [f"passage: {text}" for text in texts] if self._use_prefix else texts
        vectors = model.encode(
            prepared, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        prepared = f"query: {text}" if self._use_prefix else text
        vector = model.encode(
            prepared, normalize_embeddings=True, show_progress_bar=False
        )
        return vector.tolist()


def get_embedding_model() -> MultilingualEmbeddings:
    """Return a process-wide embedding model (loaded once)."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = MultilingualEmbeddings(EMBEDDING_MODEL_NAME)
    return _embedding_model


# ---------------------------------------------------------------------------
# Paths / validation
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


def user_root(user_id: str) -> Path:
    return DATA_DIR / "users" / _validate_user_id(user_id)


def pdfs_dir(user_id: str) -> Path:
    return user_root(user_id) / "pdfs"


def store_dir(user_id: str) -> Path:
    return user_root(user_id) / "vectorstore"


def doc_dir(user_id: str, doc_id: str) -> Path:
    return store_dir(user_id) / _validate_doc_id(doc_id)


def get_chunks_path(user_id: str, doc_id: str) -> Path:
    return doc_dir(user_id, doc_id) / "chunks.jsonl"


def _index_path(user_id: str, doc_id: str) -> Path:
    return doc_dir(user_id, doc_id) / "db_faiss"


def _meta_path(user_id: str, doc_id: str) -> Path:
    return doc_dir(user_id, doc_id) / "meta.json"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_HEADING_START_RE = re.compile(
    r"^(?:" + "|".join(re.escape(word) for word in HEADING_WORDS) + r")\b", re.I
)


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
# Ingestion
# ---------------------------------------------------------------------------
def save_uploaded_pdf(user_id: str, uploaded_file: Any) -> tuple[str, Path, str]:
    """Validate and persist an uploaded PDF inside the user's vault."""
    raw = bytes(uploaded_file.getbuffer())
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File is larger than the {MAX_UPLOAD_MB} MB limit.")
    if b"%PDF" not in raw[:1024]:
        raise ValueError("The uploaded file is not a valid PDF.")

    original_name = Path(str(uploaded_file.name)).name or "document.pdf"
    if not original_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    doc_id = hashlib.sha256(raw).hexdigest()[:16]
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem)[:60]
    safe_stem = safe_stem.strip("._") or "document"

    directory = pdfs_dir(user_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{doc_id}_{safe_stem}.pdf"
    if not path.exists():
        path.write_bytes(raw)
    return doc_id, path, original_name


def load_pdf(file_path: str | Path) -> list[Document]:
    """Extract text page by page, with 1-based page metadata."""
    loader = PDFPlumberLoader(str(file_path))
    documents = loader.load()

    cleaned: list[Document] = []
    for i, doc in enumerate(documents):
        text = _clean_text(doc.page_content)
        if not text:
            continue
        metadata = dict(doc.metadata)
        page_number = int(metadata.get("page", i)) + 1  # loader is 0-based
        metadata.update(
            {
                "page": page_number,
                "source": str(file_path),
                "file_path": str(file_path),
            }
        )
        cleaned.append(Document(page_content=text, metadata=metadata))

    total_chars = sum(len(d.page_content) for d in cleaned)
    if total_chars < 30:
        raise ScannedPdfError(
            "No selectable text was found in this PDF. It is probably a scan. "
            "Run OCR first (for example with Tesseract with the Hindi/Bengali "
            "language packs) or upload a text-based PDF."
        )
    return cleaned


def create_chunks(
    documents: list[Document],
    doc_id: str,
    doc_name: str,
    language: str = DEFAULT_LANGUAGE,
) -> list[Document]:
    """Split pages at legal headings, then into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=LEGAL_SEPARATORS,
        add_start_index=True,
    )
    chunks: list[Document] = []
    for document in documents:
        for section_title, section_text in _legal_sections(document.page_content):
            section_doc = Document(
                page_content=section_text,
                metadata={**document.metadata, "section": section_title},
            )
            for chunk in splitter.split_documents([section_doc]):
                text = _clean_text(chunk.page_content)
                if len(text) < 20:
                    continue
                metadata = dict(chunk.metadata)
                metadata.update(
                    {
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "language": language,
                        "chunk_id": f"{doc_id}-{len(chunks):05d}",
                        "chunk_index": len(chunks),
                        "section": metadata.get("section") or _section_hint(text),
                    }
                )
                chunks.append(Document(page_content=text, metadata=metadata))
    return chunks


def _write_jsonl(path: Path, chunks: list[Document]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            record = {
                "page_content": chunk.page_content,
                "metadata": chunk.metadata,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_meta(user_id: str, doc_id: str, meta: dict[str, Any]) -> None:
    _meta_path(user_id, doc_id).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _meta_matches_settings(meta: dict[str, Any]) -> bool:
    try:
        return (
            meta.get("embedding_model") == EMBEDDING_MODEL_NAME
            and int(meta.get("chunk_size", -1)) == CHUNK_SIZE
            and int(meta.get("chunk_overlap", -1)) == CHUNK_OVERLAP
            and int(meta.get("parser_version", -1)) == PARSER_VERSION
        )
    except (TypeError, ValueError):
        return False


def build_index(
    user_id: str,
    doc_id: str,
    doc_name: str,
    chunks: list[Document],
    stored_path: Path,
    pages: int,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Embed chunks, persist FAISS + chunk JSONL + metadata."""
    directory = doc_dir(user_id, doc_id)
    directory.mkdir(parents=True, exist_ok=True)

    embeddings = get_embedding_model()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(_index_path(user_id, doc_id)))
    _write_jsonl(get_chunks_path(user_id, doc_id), chunks)

    meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "file_name": stored_path.name,
        "pages": pages,
        "chunks": len(chunks),
        "language": language,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "parser_version": PARSER_VERSION,
    }
    _write_meta(user_id, doc_id, meta)
    return meta


def index_uploaded_pdf(user_id: str, uploaded_file: Any) -> tuple[dict[str, Any], bool]:
    """Save + index an uploaded PDF for a user.

    Returns ``(metadata, was_newly_indexed)``.  Existing indexes with matching
    settings are reused.
    """
    user_id = _validate_user_id(user_id)
    doc_id, stored_path, doc_name = save_uploaded_pdf(user_id, uploaded_file)

    meta_file = _meta_path(user_id, doc_id)
    if meta_file.exists() and _index_path(user_id, doc_id).exists():
        try:
            existing = json.loads(meta_file.read_text(encoding="utf-8"))
            if _meta_matches_settings(existing):
                return existing, False
        except (OSError, json.JSONDecodeError):
            pass  # corrupt metadata -> rebuild

    documents = load_pdf(stored_path)
    language = detect_language(" ".join(document.page_content for document in documents))
    chunks = create_chunks(documents, doc_id, doc_name, language)
    if not chunks:
        raise ValueError("No usable text chunks could be created from this PDF.")

    meta = build_index(
        user_id, doc_id, doc_name, chunks, stored_path, len(documents), language
    )
    return meta, True


# ---------------------------------------------------------------------------
# Read / manage
# ---------------------------------------------------------------------------
def list_documents(user_id: str) -> list[dict[str, Any]]:
    """Return metadata for all usable indexes in a user's vault, newest first."""
    user_id = _validate_user_id(user_id)
    directory = store_dir(user_id)
    if not directory.exists():
        return []
    documents: list[dict[str, Any]] = []
    for entry in directory.iterdir():
        if not entry.is_dir():
            continue
        meta_file = entry / "meta.json"
        if not meta_file.exists() or not (entry / "db_faiss").exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not meta.get("doc_id") or not _DOC_ID_RE.match(str(meta["doc_id"])):
            continue
        if not _meta_matches_settings(meta):
            continue
        documents.append(meta)
    documents.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return documents


def get_document(user_id: str, doc_id: str) -> dict[str, Any] | None:
    try:
        meta_file = _meta_path(user_id, doc_id)
    except ValueError:
        return None
    if not meta_file.exists():
        return None
    try:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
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


def load_vector_store(user_id: str, doc_id: str) -> FAISS:
    """Load a document's FAISS index from disk (inside the user's vault)."""
    index_path = _index_path(user_id, doc_id)
    if not index_path.exists():
        raise DocumentNotFoundError(
            "No index found for this document. Upload the PDF again."
        )
    return FAISS.load_local(
        str(index_path),
        get_embedding_model(),
        allow_dangerous_deserialization=True,
    )


def load_chunks(user_id: str, doc_id: str) -> list[Document]:
    """Load the persisted chunks used for lexical (BM25) retrieval."""
    path = get_chunks_path(user_id, doc_id)
    if not path.exists():
        return []
    chunks: list[Document] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            chunks.append(
                Document(
                    page_content=record.get("page_content", ""),
                    metadata=record.get("metadata", {}),
                )
            )
    return chunks


def delete_document(user_id: str, doc_id: str) -> bool:
    """Remove a document's index, chunks and stored PDF from the user's vault."""
    doc_id = _validate_doc_id(doc_id)
    meta = get_document(user_id, doc_id) or {}
    directory = doc_dir(user_id, doc_id)
    if not directory.exists():
        return False
    shutil.rmtree(directory, ignore_errors=True)

    file_name = str(meta.get("file_name", "")).strip()
    if file_name:
        stored = (pdfs_dir(user_id) / Path(file_name).name).resolve()
        if stored.parent == pdfs_dir(user_id).resolve() and stored.exists():
            stored.unlink(missing_ok=True)
    return True
