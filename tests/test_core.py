"""LawBot test suite (stdlib unittest).

Covers the security-critical pieces without downloading models:

* password hashing and session lifecycle
* signup/login/logout API flow and CSRF origin checks
* per-user document isolation (filesystem + API)
* legal-section chunking in English, Hindi and Bengali
* language detection, legal-reference expansion
* cross-language citation verification
* briefing generation with a fake LLM (no network)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

TEMP_DIR = tempfile.mkdtemp(prefix="lawbot-tests-")
os.environ["LAWBOT_DATA_DIR"] = TEMP_DIR
os.environ["LAWBOT_COOKIE_SECURE"] = "0"
os.environ["LAWBOT_RERANK"] = "0"
os.environ["LAWBOT_PBKDF2_ITERATIONS"] = "1000"
os.environ.pop("GROQ_API_KEY", None)
os.environ["LAWBOT_BACKEND"] = "hf"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import auth  # noqa: E402
import db  # noqa: E402
import language  # noqa: E402
import rag_pipeline  # noqa: E402
import vector_database  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

import server  # noqa: E402


def unique_email(prefix: str = "user") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}@example.com"


def make_user(password: str = "password123") -> dict:
    return db.create_user(
        unique_email(), auth.hash_password(password), preferred_language="en"
    )


def write_fake_document(
    user_id: str,
    doc_name: str = "rental-agreement.pdf",
    text: str = "The security deposit is refundable within 30 days. [1]",
    doc_language: str = "en",
) -> str:
    """Create a metadata + chunk store without invoking embeddings."""
    doc_id = uuid.uuid4().hex[:16]
    directory = vector_database.doc_dir(user_id, doc_id)
    (directory / "db_faiss").mkdir(parents=True, exist_ok=True)
    (directory / "db_faiss" / "index.faiss").write_bytes(b"fake")

    meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "file_name": f"{doc_id}_{doc_name}",
        "pages": 1,
        "chunks": 1,
        "language": doc_language,
        "created_at": db.utc_now(),
        "embedding_model": vector_database.EMBEDDING_MODEL_NAME,
        "chunk_size": vector_database.CHUNK_SIZE,
        "chunk_overlap": vector_database.CHUNK_OVERLAP,
        "parser_version": vector_database.PARSER_VERSION,
    }
    (directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )

    chunk = {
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
    }
    (directory / "chunks.jsonl").write_text(
        json.dumps(chunk, ensure_ascii=False) + "\n", encoding="utf-8"
    )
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

    def invoke(self, prompt: str, max_tokens: int | None = None):
        self.prompts.append(prompt)
        if "six section headings" in prompt:
            return BRIEFING_RESPONSE
        return self.answer


class PasswordTests(unittest.TestCase):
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


class SessionTests(unittest.TestCase):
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


class LanguageTests(unittest.TestCase):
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


class ChunkingTests(unittest.TestCase):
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


class ReferenceExpansionTests(unittest.TestCase):
    def test_cross_script_variants(self):
        expanded = rag_pipeline._expand_legal_references("section 12")
        self.assertIn("धारा 12", expanded)
        self.assertIn("ধারা 12", expanded)
        self.assertIn("धारा १२", expanded)

    def test_localized_input(self):
        expanded = rag_pipeline._expand_legal_references("ধারা ১২")
        self.assertIn("section 12", expanded)


class VerificationTests(unittest.TestCase):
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
        normalized = rag_pipeline._normalize_citation_markers("धारा [१] और [২]")
        self.assertEqual(normalized, "धारा [1] और [2]")


class IsolationTests(unittest.TestCase):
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
        self.assertNotIn(doc_a, {
            doc["doc_id"] for doc in vector_database.list_documents(user_a["id"])
        })

    def test_api_state_is_per_user(self):
        user_a = make_user()
        user_b = make_user()
        write_fake_document(user_a["id"], "a.pdf")
        write_fake_document(user_b["id"], "b.pdf")

        with TestClient(server.app) as client:
            login_a = client.post(
                "/api/auth/login",
                json={"email": user_a["email"], "password": "password123"},
            )
            self.assertEqual(login_a.status_code, 200)
            state_a = client.get("/api/state").json()
            self.assertEqual(len(state_a["documents"]), 1)
            doc_b_id = vector_database.list_documents(user_b["id"])[0]["doc_id"]
            removed = client.delete(f"/api/documents/{doc_b_id}")
            self.assertEqual(removed.status_code, 200)
            self.assertFalse(removed.json()["deleted"])
            self.assertEqual(len(vector_database.list_documents(user_b["id"])), 1)


class ApiAuthTests(unittest.TestCase):
    def test_protected_endpoint_requires_session(self):
        with TestClient(server.app) as client:
            self.assertEqual(client.get("/api/state").status_code, 401)
            self.assertEqual(
                client.get("/api/health").status_code,
                200,
            )

    def test_signup_login_logout_flow(self):
        email = unique_email("flow")
        with TestClient(server.app) as client:
            signup = client.post(
                "/api/auth/signup",
                json={
                    "email": email,
                    "password": "password123",
                    "preferred_language": "bn",
                    "accept_notice": True,
                },
            )
            self.assertEqual(signup.status_code, 200)
            self.assertEqual(signup.json()["user"]["preferred_language"], "bn")
            self.assertTrue(client.get("/api/auth/me").json()["user"]["email"] == email)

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

    def test_signup_requires_notice_consent(self):
        with TestClient(server.app) as client:
            response = client.post(
                "/api/auth/signup",
                json={
                    "email": unique_email("noconsent"),
                    "password": "password123",
                    "accept_notice": False,
                },
            )
            self.assertEqual(response.status_code, 400)

    def test_duplicate_signup_rejected(self):
        email = unique_email("dupe")
        with TestClient(server.app) as client:
            body = {
                "email": email,
                "password": "password123",
                "accept_notice": True,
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
            updated = client.patch(
                "/api/auth/me", json={"preferred_language": "hi"}
            )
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


class BriefingTests(unittest.TestCase):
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


class FakeEmbeddings(Embeddings):
    """Deterministic 8-dimensional embeddings; no model download."""

    def embed_documents(self, texts):
        return [
            [1.0, float(len(text) % 5), 0.5, 0.25, 0.1, 0.0, 0.0, 0.1]
            for text in texts
        ]

    def embed_query(self, text):
        return [1.0, float(len(text) % 5), 0.5, 0.25, 0.1, 0.0, 0.0, 0.1]


class EndToEndTests(unittest.TestCase):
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


def tearDownModule():
    shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
