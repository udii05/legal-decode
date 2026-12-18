# Legal Decode — understand your legal documents

Legal Decode is a multi-user, multilingual RAG app for people with no legal
training. Upload a contract, notice or agreement, get a plain-language briefing,
then ask questions in English, Hindi or Bengali. Every point cites the exact
passage it came from.

**Live demo:** <https://legal-decode-seven.vercel.app> · runs on Vercel Functions
with Gemini and a private Vercel Blob store.

> **Important Notice:** This website is in its pre-production stage and has not
> been fully validated for production use. We strongly recommend refraining from
> uploading any sensitive, confidential, or personally identifiable documents at
> this time.

Legal Decode explains documents. It is not a lawyer and does not give legal advice.

---

## What it does

1. **Sign up / sign in** — each user gets a private document vault.
2. **Upload a PDF** — text is extracted with `pypdf`, split at legal headings
   (`Article`, `Section`, `धारा`, `ধারা` …), embedded via the Gemini embeddings
   API and stored in the user's vault.
3. **Read the briefing first** — what the document is, what it asks of you,
   money, dates/deadlines, risks, and what to do next, in plain language.
4. **Ask follow-ups** — in your language, with numbered citations that open the
   matching passage. Answers that cannot be verified are flagged.
5. **Delete when done** — removing a document deletes its chunks, embeddings and
   cached briefings.

A fictional sample you can use for a demo lives at
[`samples/sample-rental-agreement.pdf`](samples/sample-rental-agreement.pdf).

### Languages

| Piece | Behaviour |
|---|---|
| Document language | Detected automatically (English, Hindi, Bengali) |
| Question | Any of the three |
| Answer / briefing | User's chosen language (English / हिंदी / বাংলা) |
| Cross-language | Bengali question about an English contract works: the multilingual embedding model maps both into one search space |

The interface chrome is English; answer and briefing content are localised.

### How verification works

- Answers must cite `[1]`, `[2]` … and every citation must point to a real passage.
- When the answer and the document share a script, Legal Decode also checks
  lexical overlap with the supplied context (flag: "Citations checked").
- When the answer is in a different script from the document (e.g. Bengali
  answer, English contract), lexical overlap is meaningless, so only citation
  validity is checked and the UI says **"Citations checked · cross-language
  answer"** instead of pretending.
- Refusals are explicit: if the passages are insufficient, the model must reply
  `INSUFFICIENT_CONTEXT`.

---

## Architecture (Vercel)

```
Browser (vanilla HTML/CSS/JS)
   │  HttpOnly session cookie
   ▼
Vercel Function — Starlette (api/index.py → server.py), Fluid compute
   ├── Auth gate + Origin check (CSRF) + security headers
   ├── SSE-free JSON API: /api/state, /api/upload, /api/ask, /api/summarize
   ├── Gemini chat completions (REST)        → answers, briefings
   ├── Gemini embeddings (REST, 768-d)       → chunk vectors + query vector
   └── Private Vercel Blob store             → all persistent state
        v1/auth.json                                users + sessions
        v1/users/<user_id>/docs.json                document library
        v1/users/<user_id>/docs/<doc_id>.chunks.json  text + metadata + vectors
        v1/users/<user_id>/briefings/<scope>.json   cached briefings

Ingestion:  PDF → pypdf → legal-heading chunker (~1200 chars, 200 overlap)
            → Gemini embeddings → Blob

Retrieval:  cosine similarity over stored chunk vectors  ┐
            BM25 over the same chunk text                ┘→ Reciprocal Rank Fusion
            → top-k passages → Gemini answer with numbered citations
            → verification (citation validity + script-aware lexical overlap)
```

Why this shape: Vercel Functions have a small dependency bundle, an ephemeral
filesystem and a request-body limit, so the app ships no local models and keeps
no state on local disk. Torch, sentence-transformers and FAISS were replaced by
hosted Gemini embeddings plus an in-process cosine/BM25 hybrid. Every read from
the private Blob store uses a consistent (origin) read because accounts,
sessions and cached briefings are mutable; Vercel's CDN can otherwise serve an
overwritten blob for up to 60 seconds.

Every storage path includes the validated `user_id`, so one account can never
read, search, list or delete another account's documents. Original PDF bytes are
not persisted — only extracted text, metadata and vectors.

---

## Demo script

1. Sign up with a demo account.
2. Upload `samples/sample-rental-agreement.pdf` (fictional) or any PDF you are allowed to use.
3. The briefing appears first: key points, money, dates, risks.
4. Switch answer language to **বাংলা**, ask *"মেয়াদ শেষ হলে জামানত কখন ফেরত দিতে হবে?"* —
   the answer is in Bengali and cites the English passage. Point at the
   "cross-language" badge and explain why lexical verification is skipped there.
5. Ask *"When must the landlord refund the security deposit?"* in English, open a
   citation, show the source card.
6. Talking points:
   - hybrid retrieval (Gemini cosine + BM25 + Reciprocal Rank Fusion)
   - multilingual embeddings for cross-language search (English/Hindi/Bengali)
   - per-user vaults, session cookies, origin checks, quota and size limits
   - Vercel deployment: one Python ASGI function + private Blob store + REST APIs
   - what is *not* production-ready, and what production would add

---

## Local development

### 1. Virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Environment

Vercel is the source of truth for the environment. With the Vercel CLI logged in
and this directory linked (`vercel link`), pull the development variables:

```powershell
vercel env pull .env.local
```

That gives you `GEMINI_API_KEY`, `GEMINI_MODEL`, `BLOB_STORE_ID`,
`BLOB_READ_WRITE_TOKEN` and `VERCEL_OIDC_TOKEN`. Without any Blob credentials the
app automatically falls back to a local folder (`data/blobstore/`).

Manual minimum for a fully local run:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Run

```powershell
python run.py
```

Open <http://localhost:8501>. Upload calls the Gemini embeddings API; questions
use `GEMINI_MODEL` and the first briefing request can take 10–25 seconds.

### 4. Tests

```powershell
python -m unittest discover -s tests -v
```

31 tests, all offline (in-memory Blob store, fake embeddings/LLM): auth,
sessions, per-user isolation, chunking, language detection, legal-reference
expansion, verification, upload validation, briefing caching, and a full
PDF upload → briefing → cited answer → delete flow.

---

## Deploying to Vercel

The project is linked as `legal-decode` under the `soumi-s-projects1` scope and
uses one private Vercel Blob store (`legal-decode-blob`).

```powershell
vercel deploy --prod --yes
```

Project setup notes:

- `api/index.py` exports the Starlette `app`; `vercel.json` routes all requests
  to that one function (`maxDuration: 60`, `includeFiles: "web/**"`).
- Python version is pinned to 3.12 via `.python-version`.
- Connected storage injects `BLOB_STORE_ID` and `BLOB_READ_WRITE_TOKEN` (plus
  OIDC credentials) into production, preview and development.
- Set `GEMINI_API_KEY` and `GEMINI_MODEL` in the project environment.
- `LEGAL_DECODE_COOKIE_SECURE=1` is set for production and preview so session
  cookies are `Secure` behind HTTPS.
- `.vercelignore` keeps `.venv`, tests, legacy files and data out of the upload.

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
| `DELETE` | `/api/documents/{doc_id}` | Delete document, vectors + briefings |

All app endpoints return `401` without a valid session. State-changing requests
with a mismatched `Origin` header are rejected with `403`.

---

## Security model

### Implemented

- PBKDF2-HMAC-SHA256 password hashing (per-user salt, 260k iterations)
- Opaque session tokens; only SHA-256 hashes are stored in the auth document
- HttpOnly, SameSite=Lax cookies; `Secure` flag in production
- Per-user vaults — document ids from another account cannot be read, searched or deleted
- Upload validation (PDF magic bytes, size cap, filename sanitisation)
- Document quota per account and login/signup throttling
- CSRF origin check plus same-site cookies
- Security headers (CSP, nosniff, frame deny, referrer policy, HSTS on HTTPS)
- Delete removes chunks, embeddings and cached briefings
- Cross-language answers are honestly flagged instead of falsely "verified"
- Private Blob store; every read is a consistent read so overwrites are not stale

### Known gaps (say these out loud in the interview)

- Demo-grade persistence: accounts and sessions live in one JSON blob, so
  concurrent signups across function instances could race; production would use
  Postgres (or similar) for identity/sessions
- Rate limits and throttles are in-memory per function instance
- No email verification, password reset or 2FA
- No file encryption at rest beyond the private Blob store; original PDF bytes
  are not kept, only derived chunks and embeddings
- No antivirus scan on uploads; PDF parsing is not sandboxed
- Vercel Functions cap request bodies at ~4.5 MB on Hobby, so the 50 MB app cap
  is effectively a local/Docker limit
- Hobby-plan Function memory and 60 s duration bound large documents; a
  100-page PDF should be previewed locally before a live demo
- Blob cold reads go to origin for consistency; the first request after idle is
  slower
- Scanned PDFs need OCR first (Tesseract with `hin`/`ben` language packs) — not
  bundled
- Briefings and answers are generated by an LLM and can still be wrong; the
  citation check is a guard-rail, not a guarantee
- Document text is sent to Google's Gemini API for embedding and generation;
  there is no self-hosted model path in the Vercel version
- No streaming: briefings and answers return as one JSON response

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Enables Gemini chat + embeddings (required) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Chat model for answers/briefings |
| `GEMINI_API_BASE` | Google v1beta endpoint | Override for the Gemini REST endpoint |
| `LEGAL_DECODE_EMBEDDING_MODEL` | `gemini-embedding-001` | Multilingual embeddings model |
| `LEGAL_DECODE_EMBEDDING_DIM` | `768` | Embedding vector size |
| `LEGAL_DECODE_EMBED_BATCH` | `50` | Chunks per batch embedding request |
| `LEGAL_DECODE_CHUNK_SIZE` | `1200` | Max characters per chunk |
| `LEGAL_DECODE_CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `LEGAL_DECODE_TOP_K` | `6` | Passages sent to the LLM |
| `LEGAL_DECODE_FETCH_K` | `20` | Candidates per retriever |
| `LEGAL_DECODE_MAX_CONTEXT_CHARS` | `12000` | Q&A context budget |
| `LEGAL_DECODE_BRIEF_MAX_CHARS` | `24000` | Briefing context budget |
| `LEGAL_DECODE_MAX_NEW_TOKENS` | `700` | Q&A output cap |
| `LEGAL_DECODE_BRIEF_MAX_NEW_TOKENS` | `1400` | Briefing output cap |
| `LEGAL_DECODE_MAX_DOCS` | `10` | Documents per account |
| `LEGAL_DECODE_MAX_UPLOAD_MB` | `50` | App upload cap (platform body limit still applies on Vercel) |
| `LEGAL_DECODE_COOKIE_SECURE` | `0` (`1` in prod/preview) | Force `Secure` session cookies |
| `LEGAL_DECODE_SESSION_HOURS` | `168` | Session lifetime |
| `LEGAL_DECODE_PBKDF2_ITERATIONS` | `260000` | Password hashing work factor |
| `LEGAL_DECODE_STORAGE` | auto | `vercel` or `local` override |
| `LEGAL_DECODE_DATA_DIR` | `./data` | Local-fallback storage root |
| `LEGAL_DECODE_HOST` / `LEGAL_DECODE_PORT` | `127.0.0.1` / `8501` | Local server binding |
| `BLOB_READ_WRITE_TOKEN` / `BLOB_STORE_ID` | auto (Vercel-managed) | Blob credentials injected by the connected store |

Changing the embedding model, embedding dimension, chunk settings or parser
version makes existing indexes incompatible; they disappear from the library
until re-uploaded.

---

## Project layout

```
legal-decode/
├── api/index.py           # Vercel Function entrypoint (exports Starlette app)
├── server.py              # Starlette routes + middleware
├── rag_pipeline.py        # retrieval fusion, prompts, verification, briefings
├── vector_database.py     # pypdf, legal-heading chunker, Gemini embeddings, vault
├── storage.py             # Vercel Blob store (private, consistent reads) + local fallback
├── db.py                  # accounts, sessions, cached briefings (Blob-backed JSON)
├── auth.py                # PBKDF2, session cookies, throttling
├── language.py            # English/Hindi/Bengali detection + labels
├── run.py                 # Uvicorn launcher for local development
├── web/                   # vanilla HTML/CSS/JS frontend
├── tests/                 # offline unittest suite (31 tests)
├── samples/               # fictional sample PDF for demos
├── vercel.json            # one ASGI function, catch-all rewrite, 60 s max
├── requirements.txt       # starlette, uvicorn, pypdf, vercel-blob, dotenv, multipart
├── Dockerfile             # optional container/local deployment
├── legacy/                # old single-user Streamlit UI (reference only)
├── pdfs/, vectorstore/, data/  # pre-rework local data — ignored and unused
└── EPICS23-602.pdf        # original project report (not used at runtime)
```

---

## Limitations

- **Scanned PDFs**: `pypdf` needs a text layer. OCR first (Tesseract with
  Hindi/Bengali language data) or upload a text-based PDF.
- **Legal nuance**: the briefing explains what the document says; it cannot
  assess whether a clause is enforceable or wise.
- **Model choice**: `gemini-3.5-flash-lite` is fast and cheap for demos; larger
  Gemini models produce richer briefings at higher latency. Change `GEMINI_MODEL`
  to switch.
- **Not legal advice.** Always read the cited passage and consult a qualified
  lawyer before acting.
- The old `EPICS23-602.pdf` report still refers to the project by its previous
  name; it is a static artifact and is not shown in the app.
