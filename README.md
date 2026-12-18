# LawBot — understand your legal documents

LawBot is a multi-user, multilingual RAG app for people with no legal training.
Upload a contract, notice or agreement, get a plain-language briefing, then ask
questions in English, Hindi or Bengali. Every point cites the exact passage it
came from.

> **Important Notice:** This website is currently in its pre-production stage and
> has not yet been fully validated for production use. We strongly recommend
> refraining from uploading any sensitive, confidential, or personally
> identifiable documents at this time.

LawBot explains documents. It is not a lawyer and does not give legal advice.

---

## What it does

1. **Sign up / sign in** — each user gets a private document vault.
2. **Upload a PDF** — text is extracted, split at legal headings
   (`Article`, `Section`, `धारा`, `ধারা` …), embedded and indexed.
3. **Read the briefing first** — what the document is, what it asks of you,
   money, dates/deadlines, risks, and what to do next, in plain language.
4. **Ask follow-ups** — in your language, with numbered citations that open the
   matching passage. Answers that cannot be verified are flagged.
5. **Delete when done** — removing a document deletes its PDF, index and
   cached briefings.

### Languages

| Piece | Behaviour |
|---|---|
| Document language | Detected automatically (English, Hindi, Bengali) |
| Question | Any of the three |
| Answer / briefing | User's chosen language (English / हिंदी / বাংলা) |
| Cross-language | Bengali question about an English contract works: the multilingual embedding model maps both into one search space |

The interface chrome is English for now; answer and briefing content are
localised.

### How verification works

- Answers must cite `[1]`, `[2]` … and every citation must point to a real
  passage.
- When the answer and the document share a script, LawBot also checks lexical
  overlap with the supplied context (flag: "Citations checked").
- When the answer is in a different script from the document (e.g. Bengali
  answer, English contract), lexical overlap is meaningless, so only citation
  validity is checked and the UI says **"Citations checked · cross-language
  answer"** instead of pretending.
- Refusals are explicit: if the passages are insufficient, the model must reply
  `INSUFFICIENT_CONTEXT`.

---

## Demo script (interview)

1. Sign up (or sign in) with a demo account.
2. Upload a sample rental agreement (or any contract PDF you are allowed to use).
3. The briefing appears first: key points, money, dates, risks.
4. Switch answer language to **বাংলা**, ask *"মেয়াদ শেষ হলে কী হবে?"* — the answer
   is in Bengali and cites the English passage. Point at the "cross-language"
   badge and explain why lexical verification is skipped there.
5. Ask *"What is the security deposit?"* in English, open a citation, show the
   source card.
6. Talking points:
   - hybrid retrieval (FAISS + BM25 + Reciprocal Rank Fusion)
   - multilingual E5 embeddings instead of an English-only model
   - per-user vaults, session auth, origin checks, quota limits
   - what is *not* production-ready, and what production would add

---

## Architecture

```
Browser (vanilla HTML/CSS/JS)
   │  HttpOnly session cookie
   ▼
Starlette + Uvicorn
   ├── Auth gate (all /api routes except signup/login/health)
   ├── Origin check (CSRF defence) + security headers
   ├── SQLite: users, sessions, cached briefings
   └── Per-user vault: data/users/<user_id>/
          pdfs/<doc_id>_<name>.pdf
          vectorstore/<doc_id>/{meta.json, chunks.jsonl, db_faiss/}
                 │
                 ├── PDFPlumber → legal-heading chunker
                 ├── multilingual E5 embeddings → FAISS
                 ├── BM25 (dependency-free) → RRF fusion
                 └── prompt → LLM (Groq / Ollama / local HF)
```

Each document keeps its own FAISS index and chunk store, which makes deletion
safe and search scope explicit. Documents are never visible across accounts:
every storage path includes the authenticated user id.

---

## Setup

### 1. Virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
# if activation is blocked:
# Set-ExecutionPolicy -Scope Process Bypass; .\.venv\Scripts\Activate.ps1
```

### 2. Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Choose a model backend

**Groq (recommended for the demo)** — add to `.env`:

```
GROQ_API_KEY=your_key_here
LAWBOT_BACKEND=groq
```

No extra package is needed; the app calls Groq's HTTPS API directly.

**Ollama (local, private):**

```powershell
ollama serve
ollama pull llama3.2
```

**Built-in fallback:** `LAWBOT_BACKEND=hf` downloads a small Qwen model on first
use (weaker, but fully local).

### 4. Run

```powershell
python run.py
```

Open <http://localhost:8501>.

The first upload downloads the multilingual embedding model
(`intfloat/multilingual-e5-small`, ~470 MB). This is a one-time download.

### 5. Tests

```powershell
python -m unittest discover -s tests -v
```

27 tests, all offline: auth, sessions, per-user isolation, chunking, language
detection, legal-reference expansion, verification, briefing caching, and a full
PDF upload → briefing → cited answer flow with fake embeddings/LLM.

---

## Docker

```powershell
docker build -t lawbot .
docker run -p 8080:8080 -e GROQ_API_KEY=your_key -v lawbot-data:/data lawbot
```

Open <http://localhost:8080>.

The image installs CPU-only PyTorch and stores everything (database, PDFs,
indexes, model cache) under the `/data` volume.

### Hosting notes

- **Hugging Face Spaces (Docker, CPU)** is the easiest free option — 16 GB RAM
  is enough for the embedding model.
- **Render free tier (512 MB) is not enough** for `sentence-transformers`; use a
  paid instance or demo locally.
- Set `LAWBOT_COOKIE_SECURE=1` when serving over HTTPS (required for a hosted
  deployment).
- First upload after a cold start downloads the embedding model again unless the
  HF cache is on a persistent volume.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Health check (public) |
| `POST` | `/api/auth/signup` | Create account (`accept_notice` required) |
| `POST` | `/api/auth/login` | Sign in, sets session cookie |
| `POST` | `/api/auth/logout` | Sign out |
| `GET` | `/api/auth/me` | Current user |
| `PATCH` | `/api/auth/me` | Update preferred language |
| `GET` | `/api/state` | Documents, stats, backend, limits |
| `POST` | `/api/upload` | Multipart PDF upload + indexing |
| `POST` | `/api/ask` | `{question, doc_ids?, language?}` |
| `POST` | `/api/summarize` | `{doc_ids?, language?, refresh?}` → cached briefing |
| `DELETE` | `/api/documents/{doc_id}` | Delete document + index + briefings |

All app endpoints return `401` without a valid session. State-changing requests
with a mismatched `Origin` header are rejected with `403`.

---

## Security model

### Implemented

- PBKDF2-HMAC-SHA256 password hashing (per-user salt, 260k iterations)
- Opaque session tokens; only SHA-256 hashes are stored in SQLite
- HttpOnly, SameSite=Lax cookies; `Secure` flag in production
- Per-user filesystem vaults — document ids from another account cannot be
  read, searched or deleted
- Upload validation (PDF magic bytes, size cap, filename sanitisation)
- Document quota per account and login/signup throttling
- CSRF origin check plus same-site cookies
- Security headers (CSP, nosniff, frame deny, referrer policy, HSTS on HTTPS)
- Delete removes the PDF, FAISS index, chunks and cached briefings
- Cross-language answers are honestly flagged instead of falsely "verified"

### Known gaps (say these out loud in the interview)

- Single-process demo: rate limits and throttles are in memory
- No email verification, password reset or 2FA
- No file encryption at rest (rely on host disk encryption)
- No antivirus scan on uploads; PDF parsing is not sandboxed
- `X-Forwarded-For` is trusted for rate limiting (fine behind a trusted proxy)
- SQLite + local FAISS do not scale horizontally; production would use Postgres,
  object storage and a managed vector store
- Scanned PDFs need OCR first (Tesseract with `hin`/`ben` language packs) — not
  bundled
- Briefings and answers are generated by an LLM and can still be wrong; the
  citation check is a guard-rail, not a guarantee
- LLM providers receive document text (Groq) unless the self-hosted Ollama path
  is used

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LAWBOT_BACKEND` | `auto` | `auto`, `groq`, `ollama`, `hf` |
| `GROQ_API_KEY` | — | Enables Groq |
| `LAWBOT_GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `LAWBOT_OLLAMA_MODEL` | `llama3.2` | Local model |
| `LAWBOT_HF_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Offline fallback |
| `LAWBOT_DATA_DIR` | `./data` | Database + user vaults |
| `LAWBOT_HOST` / `LAWBOT_PORT` | `127.0.0.1` / `8501` | Server binding |
| `LAWBOT_COOKIE_SECURE` | `0` | `1` when serving over HTTPS |
| `LAWBOT_SESSION_HOURS` | `168` | Session lifetime |
| `LAWBOT_MAX_DOCS` | `10` | Documents per account |
| `LAWBOT_MAX_UPLOAD_MB` | `50` | Upload size cap |
| `LAWBOT_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Embeddings |
| `LAWBOT_TOP_K` | `6` | Passages sent to the LLM |
| `LAWBOT_FETCH_K` | `20` | Candidates per retriever |
| `LAWBOT_RERANK` | `0` | Optional cross-encoder reranking |
| `LAWBOT_MAX_CONTEXT_CHARS` | `12000` | Q&A context budget |
| `LAWBOT_BRIEF_MAX_CHARS` | `24000` | Briefing context budget |

Changing the embedding model, chunk settings or parser version makes existing
indexes incompatible; they disappear from the library until re-uploaded.

---

## Project layout

```
law-bot/
├── language.py           # English/Hindi/Bengali detection + labels
├── db.py                 # SQLite: users, sessions, cached briefings
├── auth.py               # PBKDF2, session cookies, throttling
├── vector_database.py    # per-user ingestion, multilingual embeddings, FAISS
├── rag_pipeline.py       # retrieval, prompts, verification, briefings
├── server.py             # Starlette routes + middleware
├── run.py                # Uvicorn launcher
├── web/                  # vanilla HTML/CSS/JS frontend
├── tests/                # offline unittest suite (27 tests)
├── Dockerfile
├── legacy/               # old single-user Streamlit UI (reference only)
├── pdfs/, vectorstore/   # pre-multiuser data — ignored by the new code
└── data/                 # created at runtime: lawbot.db + users/<id>/…
```

`legacy/` and the old top-level `pdfs/` / `vectorstore/` folders are from the
single-user version and are not used by the multi-user app. They can be deleted
once you no longer need them.

---

## Limitations

- **Scanned PDFs**: PDFPlumber cannot read images. OCR first (Tesseract with
  Hindi/Bengali language data) or upload a text-based PDF.
- **Legal nuance**: the briefing explains what the document says; it cannot
  assess whether a clause is enforceable or wise.
- **Small local models** (`llama3.2`, Qwen 0.5B) produce weaker Hindi/Bengali.
  Groq's 70B model is the strongest demo option.
- **Not legal advice.** Always read the cited passage and consult a qualified
  lawyer before acting.
