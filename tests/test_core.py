"""Legal Decode test suite (stdlib unittest, fully offline).

Covers the security-critical pieces without network access or model downloads:

* password hashing and session lifecycle (Vercel Blob-backed store, in-memory here)
* signup/login/logout API flow and CSRF origin checks
* per-user document isolation (storage + API)
* legal-section chunking in English, Hindi and Bengali
* language detection, legal-reference expansion
* cross-language citation verification
* upload validation (non-PDF, scanned/empty, missing embeddings key)
* briefing generation and caching with a fake LLM
* full upload -> briefing -> cited answer -> delete flow
"""

from __future__ import annotations

import json
import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

os.environ["LEGAL_DECODE_COOKIE_SECURE"] = "0"
os.environ["LEGAL_DECODE_PBKDF2_ITERATIONS"] = "1000"
os.environ["LEGAL_DECODE_STORAGE"] = "local"
os.environ["GEMINI_API_KEY"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import auth  # noqa: E402
import db  # noqa: E402
import language  # noqa: E402
import rag_pipeline  # noqa: E402
import storage  # noqa: E402
import vector_database  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402
from vector_database import Document  # noqa: E402

import server  # noqa: E402


def unique_email(prefix: str = "user") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}@example.com"


class IsolatedTestCase(unittest.TestCase):
    """Each test gets a fresh in-memory blob store and clean module state."""

    def setUp(self) -> None:
        storage.set_store(storage.InMemoryBlobStore())
        auth._attempts.clear()
        rag_pipeline._llm = None
        rag_pipeline._backend_label = None
        vector_database._embedding_model = None


def make_user(password: str = "password123", language: str = "en") -> dict:
    return db.create_user(
        unique_email(), auth.hash_password(password), preferred_language=language
    )


class FakeEmbeddings:
    """Deterministic bag-of-words embeddings (8 dims, no network)."""

    WORDS = ("deposit", "refund", "rent", "notice", "termination", "damage", "month", "day")

    def _vector(self, text: str) -> list[float]:
        lower = text.lower()
        vector = [1.0 if word in lower else 0.0 for word in self.WORDS]
        if not any(vector):
            vector[-1] = 0.01
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def write_fake_document(
    user_id: str,
    doc_name: str = "rental-agreement.pdf",
    text: str = "The security deposit is refundable within 30 days. [1]",
    doc_language: str = "en",
    doc_id: str | None = None,
) -> str:
    """Store metadata + one embedded chunk without invoking any API."""
    doc_id = doc_id or uuid.uuid4().hex[:16]
    record = {
        "page_content": text,
        "metadata": {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "page": 1,
            "section": "SECTION 1",
            "chunk_id": f"{doc_id}-00000",
            "chunk_index": 0,
            "language": doc_language,
        },
        "embedding": FakeEmbeddings().embed_documents([text])[0],
    }
    storage.put_json(
        vector_database.chunks_key(user_id, doc_id),
        {
            "doc_id": doc_id,
            "embedding_model": vector_database.EMBEDDING_MODEL_NAME,
            "embedding_dim": vector_database.EMBEDDING_DIM,
            "chunks": [record],
        },
    )
    meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "pages": 1,
        "chunks": 1,
        "language": doc_language,
        "created_at": db.utc_now(),
        "embedding_model": vector_database.EMBEDDING_MODEL_NAME,
        "embedding_dim": vector_database.EMBEDDING_DIM,
        "chunk_size": vector_database.CHUNK_SIZE,
        "chunk_overlap": vector_database.CHUNK_OVERLAP,
        "parser_version": vector_database.PARSER_VERSION,
    }
    payload = storage.get_json(vector_database.docs_key(user_id)) or {}
    documents = payload.get("documents") if isinstance(payload.get("documents"), list) else []
    documents.append(meta)
    storage.put_json(vector_database.docs_key(user_id), {"documents": documents})
    return doc_id


class FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.prompts: list[str] = []

    def invoke(self, prompt: str, max_tokens: int | None = None) -> str:
        self.prompts.append(prompt)
        return self.response


BRIEFING_RESPONSE = (
    "## What this document is\n"
    "- This is a rental agreement about a refundable security deposit [1].\n\n"
    "## What it asks of you\n"
    "- Not stated in the document.\n\n"
    "This is general information, not legal advice. Check with a qualified lawyer."
)


class RoutedFakeLLM:
    """Returns a briefing when the briefing prompt is detected, else an answer."""

    def __init__(self, answer: str):
        self.answer = answer
        self.prompts: list[str] = []

    def invoke(self, prompt: str, max_tokens: int | None = None) -> str:
        self.prompts.append(prompt)
        if "six section headings" in prompt:
            return BRIEFING_RESPONSE
        return self.answer


def build_minimal_pdf(lines: list[str]) -> bytes:
    """Build a tiny text PDF without external libraries."""
    escaped = [line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines]
    commands = ["BT", "/F1 12 Tf", "72 720 Td"]
    for index, line in enumerate(escaped):
        if index:
            commands.append("0 -18 Td")
        commands.append(f"({line}) Tj")
    commands.append("ET")
    stream = ("\n".join(commands)).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_start = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode()
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF\n"
    ).encode()
    return bytes(output)


class PasswordTests(IsolatedTestCase):
    def test_hash_and_verify(self):
        stored = auth.hash_password("correct horse battery staple")
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertTrue(auth.verify_password("correct horse battery staple", stored))
        self.assertFalse(auth.verify_password("wrong password", stored))

    def test_salts_are_unique(self):
        first = auth.hash_password("same password")
        second = auth.hash_password("same password")
        self.assertNotEqual(first, second)

    def test_password_validation(self):
        self.assertIsNone(auth.validate_password("long-enough"))
        self.assertIsNotNone(auth.validate_password("short"))
        self.assertIsNotNone(auth.validate_email("not-an-email"))


class SessionTests(IsolatedTestCase):
    def test_session_roundtrip(self):
        user = make_user()
        token = auth.create_session(user["id"])
        resolved = auth.resolve_session(token)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["id"], user["id"])

        auth.logout(token)
        self.assertIsNone(auth.resolve_session(token))

    def test_invalid_token(self):
        self.assertIsNone(auth.resolve_session("not-a-real-token"))
        self.assertIsNone(auth.resolve_session(None))

    def test_duplicate_email(self):
        email = unique_email()
        db.create_user(email, auth.hash_password("password123"))
        with self.assertRaises(db.DuplicateEmailError):
            db.create_user(email, auth.hash_password("password456"))


class AdminFlagTests(IsolatedTestCase):
    def test_admin_flag_roundtrip(self):
        email = unique_email("admin")
        user = db.create_user(email, auth.hash_password("password123"), is_admin=True)
        self.assertTrue(user["is_admin"])
        self.assertTrue(auth.public_user(user)["is_admin"])

        token = auth.create_session(user["id"])
        resolved = auth.resolve_session(token)
        self.assertTrue(auth.public_user(resolved)["is_admin"])

        plain = make_user()
        self.assertFalse(auth.public_user(plain)["is_admin"])


class LanguageTests(IsolatedTestCase):
    def test_detection(self):
        self.assertEqual(language.detect_language("This Agreement is governed by law."), "en")
        self.assertEqual(
            language.detect_language("यह समझौता धारा 12 के अंतर्गत आता है।"), "hi"
        )
        self.assertEqual(
            language.detect_language("এই চুক্তিটি ধারা ১২ এর অধীনে।"), "bn"
        )

    def test_normalize(self):
        self.assertEqual(language.normalize_language("HI"), "hi")
        self.assertEqual(language.normalize_language("fr"), "en")
        self.assertEqual(language.normalize_language(None), "en")


class ChunkingTests(IsolatedTestCase):
    def test_english_sections(self):
        text = (
            "SECTION 1 Definitions\nTenant means the person renting.\n\n"
            "SECTION 2 Rent\nRent is payable on the first day of each month."
        )
        sections = vector_database._legal_sections(text)
        headings = [heading for heading, _ in sections]
        self.assertIn("SECTION 1 Definitions", headings)
        self.assertIn("SECTION 2 Rent", headings)

    def test_hindi_sections(self):
        text = "धारा 1 परिभाषा\nकिरायेदार का अर्थ है किराए पर लेने वाला व्यक्ति।\n\nधारा 2 किराया\nकिराया हर महीने देय है।"
        sections = vector_database._legal_sections(text)
        headings = [heading for heading, _ in sections]
        self.assertTrue(any("धारा 1" in heading for heading in headings))
        self.assertTrue(any("धारा 2" in heading for heading in headings))

    def test_chunks_keep_language_and_section(self):
        documents = [
            Document(
                page_content="SECTION 1 Deposit\nDeposit is refundable.",
                metadata={"page": 1, "doc_name": "x.pdf"},
            )
        ]
        chunks = vector_database.create_chunks(
            documents, "abcdef1234567890", "x.pdf", "en"
        )
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["language"], "en")
        self.assertIn("SECTION 1", chunks[0].metadata["section"])

    def test_long_section_splits_into_bounded_chunks(self):
        text = "SECTION 1 Terms\n" + ("The tenant shall pay the rent on time. " * 120)
        documents = [Document(page_content=text, metadata={"page": 1})]
        chunks = vector_database.create_chunks(
            documents, "abcdef1234567890", "x.pdf", "en"
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(len(chunk.page_content) <= vector_database.CHUNK_SIZE for chunk in chunks)
        )
        self.assertEqual(
            [chunk.metadata["chunk_index"] for chunk in chunks],
            list(range(len(chunks))),
        )


class ReferenceExpansionTests(IsolatedTestCase):
    def test_cross_script_variants(self):
        expanded = rag_pipeline._expand_legal_references("section 12")
        self.assertIn("धारा 12", expanded)
        self.assertIn("ধারা 12", expanded)
        self.assertIn("धारा १२", expanded)

    def test_localized_input(self):
        expanded = rag_pipeline._expand_legal_references("ধারা ১২")
        self.assertIn("section 12", expanded)


class VerificationTests(IsolatedTestCase):
    context = "The security deposit is refundable within 30 days of vacating."

    def test_same_language_verified(self):
        verified, cross, support = rag_pipeline.verify_answer(
            "The deposit is refundable within 30 days [1].", self.context, 1
        )
        self.assertTrue(verified)
        self.assertFalse(cross)
        self.assertIsNotNone(support)

    def test_invalid_citation_fails(self):
        verified, _, _ = rag_pipeline.verify_answer(
            "The deposit is refundable [5].", self.context, 1
        )
        self.assertFalse(verified)

    def test_cross_language_citation_only(self):
        answer = "জামানত ৩০ দিনের মধ্যে ফেরতযোগ্য [1]।"
        verified, cross, support = rag_pipeline.verify_answer(answer, self.context, 1)
        self.assertTrue(verified)
        self.assertTrue(cross)
        self.assertIsNone(support)

    def test_citation_digits_normalized(self):
        normalized = rag_pipeline._normalize_citation_markers("धारा [१] और [२]")
        self.assertEqual(normalized, "धारा [1] और [2]")


class IsolationTests(IsolatedTestCase):
    def test_documents_are_scoped_per_user(self):
        user_a = make_user()
        user_b = make_user()
        doc_a = write_fake_document(user_a["id"], "a.pdf")
        doc_b = write_fake_document(user_b["id"], "b.pdf")

        ids_a = {doc["doc_id"] for doc in vector_database.list_documents(user_a["id"])}
        ids_b = {doc["doc_id"] for doc in vector_database.list_documents(user_b["id"])}
        self.assertIn(doc_a, ids_a)
        self.assertNotIn(doc_b, ids_a)
        self.assertIn(doc_b, ids_b)
        self.assertNotIn(doc_a, ids_b)

        self.assertIsNone(vector_database.get_document(user_a["id"], doc_b))
        self.assertFalse(vector_database.delete_document(user_a["id"], doc_b))
        self.assertIsNotNone(vector_database.get_document(user_b["id"], doc_b))

        self.assertTrue(vector_database.delete_document(user_a["id"], doc_a))
        self.assertNotIn(
            doc_a,
            {doc["doc_id"] for doc in vector_database.list_documents(user_a["id"])},
        )

    def test_api_state_is_per_user(self):
        user_a = make_user()
        user_b = make_user()
        write_fake_document(user_a["id"], "a.pdf")
        write_fake_document(user_b["id"], "b.pdf")
        doc_b_id = vector_database.list_documents(user_b["id"])[0]["doc_id"]

        with TestClient(server.app) as client:
            login_a = client.post(
                "/api/auth/login",
                json={"email": user_a["email"], "password": "password123"},
            )
            self.assertEqual(login_a.status_code, 200)
            state_a = client.get("/api/state").json()
            self.assertEqual(len(state_a["documents"]), 1)
            removed = client.delete(f"/api/documents/{doc_b_id}")
            self.assertEqual(removed.status_code, 200)
            self.assertFalse(removed.json()["deleted"])
            self.assertEqual(len(vector_database.list_documents(user_b["id"])), 1)


class ApiAuthTests(IsolatedTestCase):
    def test_protected_endpoint_requires_session(self):
        with TestClient(server.app) as client:
            self.assertEqual(client.get("/api/state").status_code, 401)
            self.assertEqual(client.get("/api/health").status_code, 200)

    def test_signup_login_logout_flow(self):
        email = unique_email("flow")
        with TestClient(server.app) as client:
            signup = client.post(
                "/api/auth/signup",
                json={
                    "email": email,
                    "password": "password123",
                    "preferred_language": "bn",
                },
            )
            self.assertEqual(signup.status_code, 200)
            self.assertEqual(signup.json()["user"]["preferred_language"], "bn")
            self.assertEqual(client.get("/api/auth/me").json()["user"]["email"], email)

            logout = client.post("/api/auth/logout")
            self.assertEqual(logout.status_code, 200)
            self.assertEqual(client.get("/api/state").status_code, 401)

            wrong = client.post(
                "/api/auth/login", json={"email": email, "password": "wrong-pass"}
            )
            self.assertEqual(wrong.status_code, 401)

            login = client.post(
                "/api/auth/login", json={"email": email, "password": "password123"}
            )
            self.assertEqual(login.status_code, 200)

    def test_signup_accepts_minimal_payload(self):
        with TestClient(server.app) as client:
            response = client.post(
                "/api/auth/signup",
                json={
                    "email": unique_email("minimal"),
                    "password": "password123",
                },
            )
            self.assertEqual(response.status_code, 200)

    def test_duplicate_signup_rejected(self):
        email = unique_email("dupe")
        with TestClient(server.app) as client:
            body = {
                "email": email,
                "password": "password123",
            }
            self.assertEqual(client.post("/api/auth/signup", json=body).status_code, 200)
            client.post("/api/auth/logout")
            self.assertEqual(client.post("/api/auth/signup", json=body).status_code, 409)

    def test_language_update_and_origin_check(self):
        user = make_user()
        with TestClient(server.app) as client:
            client.post(
                "/api/auth/login",
                json={"email": user["email"], "password": "password123"},
            )
            updated = client.patch("/api/auth/me", json={"preferred_language": "hi"})
            self.assertEqual(updated.status_code, 200)
            self.assertEqual(updated.json()["user"]["preferred_language"], "hi")

            blocked = client.patch(
                "/api/auth/me",
                json={"preferred_language": "en"},
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(blocked.status_code, 403)

            bad_language = client.patch(
                "/api/auth/me", json={"preferred_language": "fr"}
            )
            self.assertEqual(bad_language.status_code, 400)


class UploadValidationTests(IsolatedTestCase):
    def _login(self, client: TestClient) -> None:
        user = make_user()
        response = client.post(
            "/api/auth/login",
            json={"email": user["email"], "password": "password123"},
        )
        self.assertEqual(response.status_code, 200)

    def test_rejects_non_pdf(self):
        with TestClient(server.app) as client:
            self._login(client)
            response = client.post(
                "/api/upload",
                files={"file": ("notes.pdf", b"this is not a pdf", "application/pdf")},
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn("valid PDF", response.json()["error"])

    def test_rejects_pdf_without_text(self):
        with TestClient(server.app) as client:
            self._login(client)
            blank = build_minimal_pdf([" "])
            response = client.post(
                "/api/upload",
                files={"file": ("scan.pdf", blank, "application/pdf")},
            )
            self.assertEqual(response.status_code, 422)
            self.assertIn("No selectable text", response.json()["error"])

    def test_missing_gemini_key_is_reported(self):
        with TestClient(server.app) as client:
            self._login(client)
            pdf = build_minimal_pdf(
                [
                    "SECTION 1 Deposit",
                    "The security deposit is refundable within 30 days.",
                ]
            )
            response = client.post(
                "/api/upload",
                files={"file": ("rental.pdf", pdf, "application/pdf")},
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("GEMINI_API_KEY", response.json()["error"])


class BriefingTests(IsolatedTestCase):
    def test_pipeline_briefing_with_fake_llm(self):
        user = make_user()
        doc_id = write_fake_document(user["id"])
        fake = FakeLLM(BRIEFING_RESPONSE)

        with mock.patch.object(rag_pipeline, "get_llm", lambda: fake):
            result = rag_pipeline.summarize_documents(user["id"], [doc_id], "en")

        self.assertFalse(result.refused)
        self.assertIn("## What this document is", result.answer)
        self.assertGreaterEqual(len(result.sources), 1)
        self.assertEqual(result.language, "en")
        self.assertIn("Only state what the passages say", fake.prompts[0])

    def test_briefing_endpoint_caches(self):
        user = make_user()
        write_fake_document(user["id"])
        fake = FakeLLM(BRIEFING_RESPONSE)

        with TestClient(server.app) as client:
            client.post(
                "/api/auth/login",
                json={"email": user["email"], "password": "password123"},
            )
            with mock.patch.object(rag_pipeline, "get_llm", lambda: fake):
                first = client.post("/api/summarize", json={"language": "en"})
                self.assertEqual(first.status_code, 200)
                self.assertFalse(first.json()["cached"])
                self.assertIn("## What this document is", first.json()["content"])

                second = client.post("/api/summarize", json={"language": "en"})
                self.assertEqual(second.status_code, 200)
                self.assertTrue(second.json()["cached"])


class EndToEndTests(IsolatedTestCase):
    def test_upload_briefing_and_ask(self):
        user = make_user()
        pdf = build_minimal_pdf(
            [
                "SECTION 1 Definitions",
                "The security deposit is refundable within 30 days.",
                "SECTION 2 Rent",
                "Rent is payable on the first day of each month.",
            ]
        )
        fake_llm = RoutedFakeLLM("The deposit is refundable within 30 days [1].")

        with mock.patch.object(
            vector_database, "get_embedding_model", lambda: FakeEmbeddings()
        ), mock.patch.object(rag_pipeline, "get_llm", lambda: fake_llm):
            with TestClient(server.app) as client:
                client.post(
                    "/api/auth/login",
                    json={"email": user["email"], "password": "password123"},
                )
                upload = client.post(
                    "/api/upload",
                    files={"file": ("rental.pdf", pdf, "application/pdf")},
                )
                self.assertEqual(upload.status_code, 200, upload.text)
                document = upload.json()["document"]
                self.assertEqual(document["language"], "en")
                self.assertGreaterEqual(document["chunks"], 1)

                state = client.get("/api/state").json()
                self.assertEqual(len(state["documents"]), 1)

                summary = client.post(
                    "/api/summarize",
                    json={"doc_ids": [document["doc_id"]], "language": "en"},
                )
                self.assertEqual(summary.status_code, 200, summary.text)
                self.assertIn("##", summary.json()["content"])

                answer = client.post(
                    "/api/ask",
                    json={
                        "question": "When is the deposit refundable?",
                        "doc_ids": [document["doc_id"]],
                        "language": "en",
                    },
                )
                self.assertEqual(answer.status_code, 200, answer.text)
                payload = answer.json()
                self.assertIn("[1]", payload["answer"])
                self.assertTrue(payload["verified"])
                self.assertGreaterEqual(len(payload["sources"]), 1)

                removed = client.delete(f"/api/documents/{document['doc_id']}")
                self.assertTrue(removed.json()["deleted"])
                self.assertEqual(len(client.get("/api/state").json()["documents"]), 0)

                # Briefings cached for that user are cleared on delete.
                self.assertEqual(
                    storage.get_store().list(prefix=f"v1/users/{user['id']}/briefings/"),
                    [],
                )


if __name__ == "__main__":
    unittest.main()
