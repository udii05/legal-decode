"""Legal Decode Streamlit UI — light, editorial theme with citations and source cards."""

from __future__ import annotations

import html
from textwrap import dedent

import streamlit as st

from rag_pipeline import (
    AnswerResult,
    LLMUnavailableError,
    answer_query,
    describe_backend,
    invalidate_caches,
)
from vector_database import (
    ScannedPdfError,
    delete_document,
    get_stats,
    index_uploaded_pdf,
    list_documents,
)

st.set_page_config(
    page_title="Legal Decode — Grounded Legal Research",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = dedent(
    """
    <style>
    :root {
        --ink: #1c2430;
        --muted: #66707c;
        --paper: #f7f3ea;
        --card: #fffdf9;
        --line: #e7dfd1;
        --teal: #0f766e;
        --teal-dark: #0b5c56;
        --gold: #b08d57;
    }
    html, body, [class*="st-"], [data-testid="stAppViewContainer"] * {
        font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
    }
    .stApp {
        background:
            radial-gradient(1100px 480px at 8% -5%, #fff9ee 0%, rgba(255,249,238,0) 62%),
            radial-gradient(900px 420px at 100% 0%, #eef6f3 0%, rgba(238,246,243,0) 58%),
            #f7f3ea;
    }
    .block-container {
        max-width: 1080px;
        padding-top: 2.1rem;
        padding-bottom: 7rem;
    }
    h1, h2, h3, h4 {
        font-family: "Palatino Linotype", "Book Antiqua", Georgia, serif;
        color: var(--ink);
        letter-spacing: -0.02em;
    }
    p, li, label, .stMarkdown { color: var(--ink); }
    [data-testid="stSidebar"] {
        background: rgba(255,253,249,.94);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
    [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
    [data-testid="stFileUploader"] {
        background: rgba(255,253,249,.7);
        border: 1px dashed var(--line);
        border-radius: 14px;
        padding: .35rem;
    }
    [data-testid="stFileUploader"] section { background: transparent; }
    [data-testid="stChatMessage"] {
        background: rgba(255,253,249,.92);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1rem 1.1rem;
        box-shadow: 0 12px 30px -26px rgba(28,36,48,.35);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #f0f7f5;
        border-color: #d7e9e4;
    }
    [data-testid="stChatInput"] {
        border-radius: 16px;
        border: 1px solid var(--line);
        background: #fffdf9;
        box-shadow: 0 18px 40px -28px rgba(28,36,48,.4);
    }
    [data-testid="stChatInput"] textarea { color: var(--ink); }
    .stButton > button {
        border-radius: 12px;
        border: 1px solid var(--line);
        background: #fffdf9;
        color: var(--ink);
        font-weight: 600;
        padding: .42rem 1rem;
        transition: all .15s ease;
    }
    .stButton > button:hover {
        border-color: var(--teal);
        color: var(--teal-dark);
        background: #f2faf8;
    }
    .stButton > button[kind="primary"] {
        background: var(--teal);
        border-color: var(--teal);
        color: #fff;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--teal-dark);
        border-color: var(--teal-dark);
        color: #fff;
    }
    [data-testid="stExpander"] {
        background: rgba(255,253,249,.7);
        border: 1px solid var(--line);
        border-radius: 14px;
    }
    [data-testid="stExpander"] summary { font-weight: 600; color: var(--teal-dark); }
    .hero {
        background: linear-gradient(135deg, #fffdf8 0%, #f6efe2 100%);
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 2rem 2.2rem;
        box-shadow: 0 18px 40px -30px rgba(28,36,48,.45);
        margin-bottom: 1.4rem;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "";
        position: absolute;
        right: -60px;
        top: -60px;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(15,118,110,.12), rgba(15,118,110,0) 70%);
    }
    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: .55rem;
        font-size: .72rem;
        letter-spacing: .16em;
        text-transform: uppercase;
        color: var(--teal);
        font-weight: 700;
    }
    .hero-title {
        font-size: 2.55rem;
        line-height: 1.05;
        margin: .55rem 0 .6rem;
    }
    .hero-sub {
        color: var(--muted);
        font-size: 1.02rem;
        max-width: 660px;
        line-height: 1.65;
        margin: 0;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: .75rem;
        margin-bottom: 1.1rem;
    }
    .logo-mark {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: var(--teal);
        color: #fff;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 8px 18px -8px rgba(15,118,110,.6);
        flex: 0 0 auto;
    }
    .logo-mark svg { width: 24px; height: 24px; }
    .brand-name {
        font-family: "Palatino Linotype", Georgia, serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--ink);
        line-height: 1.1;
    }
    .brand-tag {
        font-size: .7rem;
        color: var(--muted);
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        padding: .28rem .62rem;
        border-radius: 999px;
        font-size: .72rem;
        font-weight: 600;
        border: 1px solid var(--line);
        background: #fffdf9;
        color: var(--muted);
        margin-bottom: .35rem;
    }
    .badge .dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--teal);
        flex: 0 0 auto;
    }
    .badge.warn { background: #fff7e6; border-color: #f0dfba; color: #8a6418; }
    .badge.warn .dot { background: #c58a12; }
    .badge.bad { background: #fdf0ee; border-color: #f0cfc9; color: #9b3d2f; }
    .badge.bad .dot { background: #b4473a; }
    .source-card {
        background: #fffdf9;
        border: 1px solid var(--line);
        border-left: 3px solid var(--gold);
        border-radius: 12px;
        padding: .8rem .95rem;
        margin-bottom: .65rem;
    }
    .source-head {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        font-size: .78rem;
        font-weight: 700;
        color: var(--teal-dark);
        margin-bottom: .35rem;
    }
    .source-snippet {
        font-size: .84rem;
        line-height: 1.55;
        color: #4d5661;
        margin: 0;
    }
    .answer-note {
        font-size: .75rem;
        color: var(--muted);
        margin-top: .7rem;
    }
    .empty-card {
        background: rgba(255,253,249,.78);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.3rem 1.4rem;
        margin-top: 1rem;
    }
    .step { display: flex; gap: .8rem; margin-bottom: .85rem; }
    .step:last-child { margin-bottom: 0; }
    .step-num {
        width: 26px;
        height: 26px;
        flex: 0 0 26px;
        border-radius: 50%;
        background: #e8f3f0;
        color: var(--teal-dark);
        font-size: .76rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .step-title { font-weight: 700; font-size: .9rem; color: var(--ink); }
    .step-copy { color: var(--muted); font-size: .84rem; line-height: 1.5; }
    .small-muted { color: var(--muted); font-size: .78rem; line-height: 1.5; }
    hr { border-color: var(--line); }
    @media (max-width: 640px) {
        .block-container { padding-top: 1.2rem; }
        .hero { padding: 1.35rem 1.4rem; border-radius: 18px; }
        .hero-title { font-size: 1.95rem; }
        .hero-sub { font-size: .94rem; }
    }
    </style>
    """
)

LOGO_SVG = dedent(
    """
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"
         stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M12 3v18M7 21h10M5 7h14"/>
        <path d="M5 7l-2.6 6.2a3.2 3.2 0 0 0 5.2 0L5 7z"/>
        <path d="M19 7l-2.6 6.2a3.2 3.2 0 0 0 5.2 0L19 7z"/>
    </svg>
    """
)

BRAND_HTML = f"""
<div class="brand">
    <div class="logo-mark">{LOGO_SVG}</div>
    <div>
        <div class="brand-name">Legal Decode</div>
        <div class="brand-tag">Grounded legal research</div>
    </div>
</div>
"""

HERO_HTML = f"""
<div class="hero">
    <div class="hero-kicker">
        <span class="logo-mark" style="width:26px;height:26px;border-radius:8px;">{LOGO_SVG}</span>
        Document-grounded AI
    </div>
    <h1 class="hero-title">Legal answers,<br>anchored to the source.</h1>
    <p class="hero-sub">
        Upload statutes, judgments or contracts. Legal Decode retrieves the passages that
        matter, answers with numbered citations, and flags anything it cannot verify.
    </p>
</div>
"""

EMPTY_HTML = """
<div class="empty-card">
    <div class="step">
        <div class="step-num">1</div>
        <div>
            <div class="step-title">Add a PDF</div>
            <div class="step-copy">Use the uploader in the sidebar. Each document gets its own searchable index.</div>
        </div>
    </div>
    <div class="step">
        <div class="step-num">2</div>
        <div>
            <div class="step-title">Choose the documents to search</div>
            <div class="step-copy">Select one or more documents. Retrieval runs only inside your selection.</div>
        </div>
    </div>
    <div class="step">
        <div class="step-num">3</div>
        <div>
            <div class="step-title">Ask a question</div>
            <div class="step-copy">Answers cite passages like [1] and [2]. Open the sources to verify every claim.</div>
        </div>
    </div>
</div>
"""

DISCLAIMER = (
    '<div class="small-muted" style="margin-top:2rem;padding-top:1rem;'
    'border-top:1px solid #e7dfd1;">Legal Decode provides document-grounded information, '
    "not legal advice. Always verify against the original source.</div>"
)


# ---------------------------------------------------------------------------
# State / helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("processed_uploads", set())


def _remove_document(doc_id: str) -> None:
    delete_document(doc_id)
    invalidate_caches()
    st.session_state.uploader_key += 1
    st.session_state.processed_uploads.clear()
    st.session_state.messages = []
    st.session_state.selected_docs = [doc["doc_id"] for doc in list_documents()]


def _backend_badge(kind: str, label: str) -> str:
    if kind.endswith("unavailable") or kind == "groq-missing":
        css_class = "badge bad"
    elif kind == "hf":
        css_class = "badge warn"
    else:
        css_class = "badge"
    return (
        f'<span class="{css_class}"><span class="dot"></span>'
        f"{html.escape(label)}</span>"
    )


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources · {len(sources)} passage{'s' if len(sources) != 1 else ''}"):
        for source in sources:
            name = html.escape(str(source.get("doc_name") or "Document"))
            page = html.escape(str(source.get("page", "?")))
            section = html.escape(str(source.get("section") or ""))
            snippet = html.escape(str(source.get("snippet") or ""))
            heading = f"[{source.get('index', '?')}] {name} · page {page}"
            if section:
                heading += f" · {section[:70]}"
            st.markdown(
                (
                    '<div class="source-card">'
                    f'<div class="source-head"><span>{heading}</span></div>'
                    f'<p class="source-snippet">{snippet}</p>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def _render_assistant_message(message: dict) -> None:
    st.markdown(message.get("content", ""))
    if message.get("refused"):
        st.markdown(
            '<div class="badge warn"><span class="dot"></span>'
            "No supporting passage found</div>",
            unsafe_allow_html=True,
        )
    elif message.get("verified") is False:
        st.markdown(
            '<div class="badge warn"><span class="dot"></span>'
            "Unverified — check the citations before relying on this</div>",
            unsafe_allow_html=True,
        )
    _render_sources(message.get("sources") or [])
    backend = message.get("backend")
    if backend:
        count = len(message.get("sources") or [])
        st.markdown(
            f'<div class="answer-note">Generated with {html.escape(str(backend))} · '
            f"{count} source passage{'s' if count != 1 else ''} retrieved</div>",
            unsafe_allow_html=True,
        )


def _render_answer(result: AnswerResult) -> None:
    _render_assistant_message(
        {
            "content": result.answer,
            "sources": [source.as_dict() for source in result.sources],
            "verified": result.verified,
            "refused": result.refused,
            "backend": result.backend,
        }
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
_init_state()
st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown(BRAND_HTML, unsafe_allow_html=True)
    backend_kind, backend_label = describe_backend()
    st.markdown(_backend_badge(backend_kind, backend_label), unsafe_allow_html=True)

    if backend_kind == "hf":
        st.markdown(
            '<div class="small-muted">Using the built-in model. For stronger local '
            "answers, start Ollama with <code>ollama serve</code>.</div>",
            unsafe_allow_html=True,
        )
    elif backend_kind == "groq-missing":
        st.markdown(
            '<div class="small-muted">Install it with '
            "<code>pip install langchain-groq</code>.</div>",
            unsafe_allow_html=True,
        )
    elif backend_kind.endswith("unavailable"):
        st.markdown(
            '<div class="small-muted">Start Ollama with <code>ollama serve</code>, or '
            "set <code>GROQ_API_KEY</code> to use Groq.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### Document library")
    uploads = st.file_uploader(
        "Add PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )

    newly_indexed = False
    if uploads:
        for uploaded in uploads:
            signature = f"{uploaded.name}:{getattr(uploaded, 'size', 0)}"
            if signature in st.session_state.processed_uploads:
                continue
            try:
                with st.status(f"Indexing {uploaded.name}", expanded=False) as status:
                    meta, created = index_uploaded_pdf(uploaded)
                    status.update(
                        label=(
                            f"Indexed {meta['doc_name']}"
                            if created
                            else f"{meta['doc_name']} already indexed"
                        ),
                        state="complete",
                    )
                st.session_state.processed_uploads.add(signature)
                newly_indexed = newly_indexed or created
                if created:
                    st.toast(f"Indexed {meta['doc_name']}")
            except ScannedPdfError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not index {uploaded.name}: {exc}")

    if newly_indexed:
        invalidate_caches()
        st.session_state.selected_docs = [doc["doc_id"] for doc in list_documents()]
        st.rerun()

    documents = list_documents()
    selected_ids: list[str] = []
    if documents:
        valid_ids = [doc["doc_id"] for doc in documents]
        stored_selection = st.session_state.get("selected_docs")
        if not isinstance(stored_selection, list) or any(
            doc_id not in valid_ids for doc_id in stored_selection
        ):
            st.session_state.selected_docs = valid_ids

        labels = {doc["doc_id"]: doc["doc_name"] for doc in documents}
        selected_ids = st.multiselect(
            "Search within",
            options=valid_ids,
            format_func=lambda doc_id: labels.get(doc_id, "Document"),
            key="selected_docs",
        )
        stats = get_stats(selected_ids)
        st.markdown(
            f'<div class="small-muted">{stats["documents"]} document'
            f'{"s" if stats["documents"] != 1 else ""} · {stats["chunks"]} passages · '
            f'{stats["pages"]} pages</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Manage documents"):
            for document in documents:
                cols = st.columns([0.8, 0.2])
                cols[0].markdown(
                    f"**{html.escape(document['doc_name'])}**<br>"
                    f'<span class="small-muted">{document.get("chunks", 0)} passages · '
                    f'{document.get("pages", 0)} pages</span>',
                    unsafe_allow_html=True,
                )
                cols[1].button(
                    "Remove",
                    key=f"remove_{document['doc_id']}",
                    on_click=_remove_document,
                    args=(document["doc_id"],),
                )
    else:
        st.markdown(
            '<div class="small-muted">No documents yet. Add a PDF to get started.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<div class="small-muted">Hybrid retrieval · citation checks · '
        "per-document indexes</div>",
        unsafe_allow_html=True,
    )

st.markdown(HERO_HTML, unsafe_allow_html=True)

if not documents:
    st.markdown(EMPTY_HTML, unsafe_allow_html=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            _render_assistant_message(message)
        else:
            st.markdown(message.get("content", ""))

can_ask = bool(documents) and bool(selected_ids)
question = st.chat_input(
    "Ask a question about the selected documents…",
    disabled=not can_ask,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages and drafting a grounded answer…"):
            try:
                result = answer_query(question, doc_ids=selected_ids)
                _render_answer(result)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "sources": [source.as_dict() for source in result.sources],
                        "verified": result.verified,
                        "refused": result.refused,
                        "backend": result.backend,
                    }
                )
            except LLMUnavailableError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Something went wrong while answering: {exc}")

st.markdown(DISCLAIMER, unsafe_allow_html=True)
