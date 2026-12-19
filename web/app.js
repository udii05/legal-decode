'use strict';

/* ------------------------------------------------------------------ */
/* State                                                               */
/* ------------------------------------------------------------------ */
const state = {
    user: null,
    language: 'en',
    documents: [],
    selected: new Set(),
    messages: [],
    backend: { kind: '', label: 'Connecting…' },
    busy: false,
    uploading: false,
    briefingBusy: false,
    initialized: false,
    view: 'guest',
    booted: false,
    authTab: 'login',
};

let messageSeq = 0;
const nextMessageId = () => `m${++messageSeq}`;

const LANG_LABELS = { en: 'English', hi: 'हिंदी', bn: 'বাংলা' };
const LANG_SHORT = { en: 'EN', hi: 'HI', bn: 'BN' };

const els = {
    bootScreen: document.getElementById('bootScreen'),
    authView: document.getElementById('authView'),
    appShell: document.getElementById('appShell'),
    landingView: document.getElementById('landingView'),
    uploadView: document.getElementById('uploadView'),
    chatView: document.getElementById('chatView'),
    landingUpload: document.getElementById('landingUpload'),
    landingFileInput: document.getElementById('landingFileInput'),
    uploadViewZone: document.getElementById('uploadViewZone'),
    uploadViewInput: document.getElementById('uploadViewInput'),
    uploadLibrary: document.getElementById('uploadLibrary'),
    uploadLibraryFiles: document.getElementById('uploadLibraryFiles'),
    uploadLibraryStats: document.getElementById('uploadLibraryStats'),
    guestSignInBtn: document.getElementById('guestSignInBtn'),
    guestSignUpBtn: document.getElementById('guestSignUpBtn'),
    authBackBtn: document.getElementById('authBackBtn'),
    topContinue: document.getElementById('topContinue'),
    startResearchBtn: document.getElementById('startResearchBtn'),
    addDocumentsBtn: document.getElementById('addDocumentsBtn'),
    fileCount: document.getElementById('fileCount'),
    landingLibrary: document.getElementById('landingLibrary'),
    landingFiles: document.getElementById('landingFiles'),
    libraryStats: document.getElementById('libraryStats'),
    libraryHint: document.getElementById('libraryHint'),
    viewLibraryBtn: document.getElementById('viewLibraryBtn'),
    qText: document.getElementById('qText'),
    qSrc: document.getElementById('qSrc'),
    sidebar: document.getElementById('sidebar'),
    sidebarBackdrop: document.getElementById('sidebarBackdrop'),
    menuBtn: document.getElementById('menuBtn'),
    backendBadge: document.getElementById('backendBadge'),
    backendLabel: document.getElementById('backendLabel'),
    uploadZone: document.getElementById('uploadZone'),
    fileInput: document.getElementById('fileInput'),
    uploadProgress: document.getElementById('uploadProgress'),
    selectAll: document.getElementById('selectAll'),
    selectAllChips: document.getElementById('selectAllChips'),
    documentList: document.getElementById('documentList'),
    docChips: document.getElementById('docChips'),
    docStats: document.getElementById('docStats'),
    statusPill: document.getElementById('statusPill'),
    statusLabel: document.getElementById('statusLabel'),
    emptyState: document.getElementById('emptyState'),
    quickPrompts: document.getElementById('quickPrompts'),
    messages: document.getElementById('messages'),
    askForm: document.getElementById('askForm'),
    questionInput: document.getElementById('questionInput'),
    sendBtn: document.getElementById('sendBtn'),
    composerHint: document.getElementById('composerHint'),
    toastStack: document.getElementById('toastStack'),
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingTitle: document.getElementById('loadingTitle'),
    loadingSub: document.getElementById('loadingSub'),
    briefingBtn: document.getElementById('briefingBtn'),
    authLead: document.getElementById('authLead'),
    loginForm: document.getElementById('loginForm'),
    loginEmail: document.getElementById('loginEmail'),
    loginPassword: document.getElementById('loginPassword'),
    loginError: document.getElementById('loginError'),
    loginSubmit: document.getElementById('loginSubmit'),
    signupForm: document.getElementById('signupForm'),
    signupEmail: document.getElementById('signupEmail'),
    signupPassword: document.getElementById('signupPassword'),
    signupLanguage: document.getElementById('signupLanguage'),
    signupConsent: document.getElementById('signupConsent'),
    signupError: document.getElementById('signupError'),
    signupSubmit: document.getElementById('signupSubmit'),
    landingEmail: document.getElementById('landingEmail'),
    uploadEmail: document.getElementById('uploadEmail'),
    sidebarEmail: document.getElementById('sidebarEmail'),
};

const SCALES_SVG = `
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M12 3v18M7 21h10M5 7h14"/>
    <path d="M5 7l-2.6 6.2a3.2 3.2 0 0 0 5.2 0L5 7z"/>
    <path d="M19 7l-2.6 6.2a3.2 3.2 0 0 0 5.2 0L19 7z"/>
</svg>`;

const TRASH_SVG = `
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5"/>
</svg>`;

const PDF_ICON_SVG = `
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M6 2h8l5 5v15H6z"/>
    <path d="M14 2v6h5M8 14h8M8 18h6"/>
</svg>`;

const QUOTES = [
    {
        html: '&ldquo;Deficiency means any <mark>fault, imperfection, shortcoming or inadequacy</mark> in the quality, nature and manner of performance which is required to be maintained by or under any law for the time being in force.&rdquo;',
        src: '1 \u00b7 CONSUMER-PROTECTION-ACT-2019.PDF \u00b7 PAGE 7',
    },
    {
        html: '&ldquo;A consumer may <mark>file a complaint before the District Commission</mark> in relation to any goods sold or delivered or any service provided.&rdquo;',
        src: '2 \u00b7 CONSUMER-PROTECTION-ACT-2019.PDF \u00b7 PAGE 12',
    },
];

/* ------------------------------------------------------------------ */
/* API                                                                 */
/* ------------------------------------------------------------------ */
async function api(url, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set('Accept', 'application/json');
    if (options.body && !(options.body instanceof FormData)) {
        headers.set('Content-Type', 'application/json');
    }

    const response = await fetch(url, { ...options, headers, credentials: 'same-origin' });
    const text = await response.text();
    let data = null;
    if (text) {
        try {
            data = JSON.parse(text);
        } catch {
            data = null;
        }
    }

    if (response.status === 401 && !url.startsWith('/api/auth/')) {
        if (state.user) {
            handleSessionExpired();
        }
        throw new Error((data && data.error) || 'Please sign in again.');
    }

    if (!response.ok) {
        throw new Error((data && data.error) || `Request failed (${response.status})`);
    }
    return data;
}

/* ------------------------------------------------------------------ */
/* UI helpers                                                          */
/* ------------------------------------------------------------------ */
function setStatus(label, busy = false) {
    els.statusLabel.textContent = label;
    els.statusPill.classList.toggle('busy', Boolean(busy));
}

function toast(message, type = '') {
    const node = document.createElement('div');
    node.className = `toast ${type}`.trim();
    node.textContent = message;
    els.toastStack.append(node);
    setTimeout(() => {
        node.style.opacity = '0';
        node.style.transform = 'translateY(6px)';
        setTimeout(() => node.remove(), 200);
    }, 4200);
}

function openSidebar() {
    els.sidebar.classList.add('open');
    els.sidebarBackdrop.classList.add('show');
    els.menuBtn.setAttribute('aria-expanded', 'true');
}

function closeSidebar() {
    els.sidebar.classList.remove('open');
    els.sidebarBackdrop.classList.remove('show');
    els.menuBtn.setAttribute('aria-expanded', 'false');
}

function scrollToBottom() {
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
}

function autoResize() {
    const input = els.questionInput;
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

function selectedDocuments() {
    return state.documents.filter((doc) => state.selected.has(doc.doc_id));
}

function updateSendButton() {
    els.sendBtn.disabled = !canSend();
}

function canSend() {
    return (
        !state.busy &&
        !state.uploading &&
        !state.briefingBusy &&
        state.selected.size > 0 &&
        els.questionInput.value.trim().length > 0
    );
}

function updateComposer() {
    const hasDocuments = state.documents.length > 0;
    const hasSelection = state.selected.size > 0;
    const disabled = !hasSelection || state.busy || state.uploading;

    els.questionInput.disabled = disabled;
    els.questionInput.placeholder = !hasDocuments
        ? 'Add a PDF to the library to begin…'
        : !hasSelection
            ? 'Select at least one document to search…'
            : 'Ask a question about the selected documents…';

    els.composerHint.textContent = !hasDocuments
        ? 'Add a PDF to the library to begin.'
        : !hasSelection
            ? 'Select at least one document to search.'
            : `Searching ${state.selected.size} document${state.selected.size === 1 ? '' : 's'} · answering in ${LANG_LABELS[state.language] || 'English'}.`;

    document.querySelectorAll('#quickPrompts button').forEach((button) => {
        button.disabled = disabled;
    });

    if (els.briefingBtn) {
        els.briefingBtn.disabled = !hasSelection || state.briefingBusy || state.uploading;
    }

    updateSendButton();
}

function showUploadProgress(text) {
    els.uploadProgress.textContent = text;
    els.uploadProgress.classList.remove('hidden');
}

function hideUploadProgress() {
    els.uploadProgress.classList.add('hidden');
    els.uploadProgress.textContent = '';
}

function showLoadingOverlay(title, subtitle) {
    els.loadingTitle.textContent = title || 'Reading your document…';
    els.loadingSub.textContent = subtitle || 'Extracting text, creating chunks and building the index.';
    els.loadingOverlay.classList.remove('hidden');
}

function updateLoadingOverlay(title, subtitle) {
    if (title) {
        els.loadingTitle.textContent = title;
    }
    if (subtitle) {
        els.loadingSub.textContent = subtitle;
    }
}

function hideLoadingOverlay() {
    els.loadingOverlay.classList.add('hidden');
}

function nextPaint() {
    return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function syncLanguageSelects() {
    document.querySelectorAll('.lang-select').forEach((select) => {
        if ([...select.options].some((option) => option.value === state.language)) {
            select.value = state.language;
        }
    });
}

function updateUserLabels() {
    const email = state.user ? state.user.email : '';
    if (els.landingEmail) {
        els.landingEmail.textContent = email;
    }
    if (els.uploadEmail) {
        els.uploadEmail.textContent = email;
    }
    if (els.sidebarEmail) {
        els.sidebarEmail.textContent = email;
    }
}

/* ------------------------------------------------------------------ */
/* Auth                                                                */
/* ------------------------------------------------------------------ */
function showAuthError(element, message) {
    element.textContent = message;
    element.classList.remove('hidden');
}

function hideAuthError(element) {
    element.textContent = '';
    element.classList.add('hidden');
}

function setButtonBusy(button, busy, busyLabel) {
    if (!button) {
        return;
    }
    if (busy) {
        button.dataset.idleLabel = button.textContent;
        button.textContent = busyLabel || 'Working…';
        button.disabled = true;
    } else {
        button.textContent = button.dataset.idleLabel || button.textContent;
        button.disabled = false;
    }
}

function setAuthTab(tab) {
    state.authTab = tab === 'signup' ? 'signup' : 'login';
    const signup = state.authTab === 'signup';

    document.querySelectorAll('.auth-tab').forEach((button) => {
        button.classList.toggle('active', button.dataset.authTab === state.authTab);
    });

    els.loginForm.classList.toggle('hidden', signup);
    els.signupForm.classList.toggle('hidden', !signup);
    els.authLead.textContent = signup
        ? 'Create a private workspace for your documents.'
        : 'Welcome back. Sign in to your private document workspace.';
    hideAuthError(els.loginError);
    hideAuthError(els.signupError);
}

function showAuth(tab) {
    state.view = 'auth';
    stopQuoteCycle();
    els.bootScreen.classList.add('hidden');
    els.authView.classList.remove('hidden');
    els.appShell.classList.add('hidden');
    document.body.classList.add('auth-mode');
    if (tab === 'login' || tab === 'signup') {
        setAuthTab(tab);
    }
    syncLanguageSelects();
}

function showApp() {
    els.bootScreen.classList.add('hidden');
    els.authView.classList.add('hidden');
    els.appShell.classList.remove('hidden');
    document.body.classList.remove('auth-mode');
    updateUserLabels();
    syncLanguageSelects();
}

async function handleLogin(event) {
    event.preventDefault();
    hideAuthError(els.loginError);

    const email = els.loginEmail.value.trim();
    const password = els.loginPassword.value;
    if (!email || !password) {
        showAuthError(els.loginError, 'Enter your email and password.');
        return;
    }

    setButtonBusy(els.loginSubmit, true, 'Signing in…');
    try {
        const data = await api('/api/auth/login', {
            method: 'POST',
            body: JSON.stringify({ email, password }),
        });
        els.loginPassword.value = '';
        await enterApp(data.user);
    } catch (error) {
        showAuthError(els.loginError, error.message || 'Could not sign in.');
    } finally {
        setButtonBusy(els.loginSubmit, false);
    }
}

async function handleSignup(event) {
    event.preventDefault();
    hideAuthError(els.signupError);

    const email = els.signupEmail.value.trim();
    const password = els.signupPassword.value;
    const language = els.signupLanguage.value || 'en';

    if (!email || !password) {
        showAuthError(els.signupError, 'Enter an email and a password.');
        return;
    }
    if (password.length < 8) {
        showAuthError(els.signupError, 'Password must be at least 8 characters.');
        return;
    }
    if (!els.signupConsent.checked) {
        showAuthError(els.signupError, 'Please confirm the notice before creating an account.');
        return;
    }

    setButtonBusy(els.signupSubmit, true, 'Creating account…');
    try {
        const data = await api('/api/auth/signup', {
            method: 'POST',
            body: JSON.stringify({
                email,
                password,
                preferred_language: language,
                accept_notice: true,
            }),
        });
        els.signupPassword.value = '';
        els.signupConsent.checked = false;
        await enterApp(data.user);
    } catch (error) {
        showAuthError(els.signupError, error.message || 'Could not create the account.');
    } finally {
        setButtonBusy(els.signupSubmit, false);
    }
}

async function enterApp(user) {
    state.user = user;
    state.language = user.preferred_language || 'en';
    state.initialized = false;
    state.messages = [];
    syncLanguageSelects();
    showApp();
    showUploadView();
    await loadState();
    renderAll();
}

function handleSessionExpired() {
    state.user = null;
    state.documents = [];
    state.selected = new Set();
    state.messages = [];
    state.initialized = false;
    showAuth('login');
    toast('Your session expired. Please sign in again.', 'warn');
}

async function handleLogout() {
    try {
        await api('/api/auth/logout', { method: 'POST' });
    } catch {
        /* session may already be gone */
    }
    state.user = null;
    state.documents = [];
    state.selected = new Set();
    state.messages = [];
    state.initialized = false;
    showGuestLanding();
    toast('Signed out.');
}

/* ------------------------------------------------------------------ */
/* View switching                                                      */
/* ------------------------------------------------------------------ */
function showGuestLanding() {
    state.view = 'guest';
    els.bootScreen.classList.add('hidden');
    els.authView.classList.add('hidden');
    document.body.classList.remove('auth-mode');
    els.appShell.classList.remove('hidden', 'uploading');
    els.appShell.classList.add('landing', 'guest');
    els.landingView.classList.remove('hidden');
    els.uploadView.classList.add('hidden');
    els.chatView.classList.add('hidden');
    closeSidebar();
    renderLandingLibrary();
    scheduleQuote(activeQuote);
    window.scrollTo({ top: 0, behavior: 'auto' });
}

function showUploadView() {
    if (!state.user) {
        showGuestLanding();
        return;
    }
    state.view = 'upload';
    stopQuoteCycle();
    els.bootScreen.classList.add('hidden');
    els.authView.classList.add('hidden');
    document.body.classList.remove('auth-mode');
    els.appShell.classList.remove('hidden', 'landing', 'guest');
    els.appShell.classList.add('uploading');
    els.landingView.classList.add('hidden');
    els.uploadView.classList.remove('hidden');
    els.chatView.classList.add('hidden');
    closeSidebar();
    updateUserLabels();
    syncLanguageSelects();
    renderUploadLibrary();
    window.scrollTo({ top: 0, behavior: 'auto' });
}

function showChatView() {
    if (!state.user) {
        showGuestLanding();
        return;
    }
    if (!state.documents.length) {
        showUploadView();
        return;
    }
    if (!state.selected.size) {
        state.selected = new Set(state.documents.map((doc) => doc.doc_id));
    }

    state.view = 'chat';
    stopQuoteCycle();
    els.appShell.classList.remove('hidden', 'landing', 'guest', 'uploading');
    els.landingView.classList.add('hidden');
    els.uploadView.classList.add('hidden');
    els.chatView.classList.remove('hidden');
    renderAll();
    window.scrollTo({ top: 0, behavior: 'auto' });
    requestAnimationFrame(() => els.questionInput.focus());

    if (!state.messages.length && state.selected.size) {
        generateBriefing({ refresh: false, silent: true });
    }
}

function scrollToUpload() {
    els.landingUpload.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function openWorkspaceOrUpload() {
    if (!state.user) {
        showAuth('login');
        return;
    }
    if (state.documents.length) {
        showChatView();
    } else {
        showUploadView();
    }
}

const QUOTE_INTERVALS = [3000, 7000];
let activeQuote = 0;
let quoteTimer = null;

function showQuote(index) {
    const quote = QUOTES[index];
    if (!quote) {
        return;
    }
    els.qText.innerHTML = quote.html;
    els.qSrc.textContent = quote.src;
    document.querySelectorAll('.dcite').forEach((citation) => {
        citation.classList.toggle('act', Number(citation.dataset.quote) === index);
    });
}

function stopQuoteCycle() {
    if (quoteTimer !== null) {
        clearTimeout(quoteTimer);
        quoteTimer = null;
    }
}

function scheduleQuote(index) {
    stopQuoteCycle();
    activeQuote = Number(index) || 0;
    showQuote(activeQuote);
    quoteTimer = setTimeout(() => {
        scheduleQuote(activeQuote === 0 ? 1 : 0);
    }, QUOTE_INTERVALS[activeQuote] ?? 3000);
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */
function renderBackend() {
    const kind = state.backend.kind || '';
    let className = 'backend';
    if (kind.endsWith('unavailable') || kind === 'groq-missing') {
        className += ' bad';
    } else if (kind === 'hf') {
        className += ' warn';
    }
    els.backendBadge.className = className;
    els.backendLabel.textContent = state.backend.label || 'Connecting…';
    els.backendBadge.title = state.backend.label || '';
}

function makeLibraryCard(doc) {
    const card = document.createElement('article');
    card.className = 'library-card';
    card.tabIndex = 0;

    const icon = document.createElement('div');
    icon.className = 'pdf-icon';
    icon.innerHTML = PDF_ICON_SVG;

    const info = document.createElement('div');
    info.className = 'library-card-info';

    const title = document.createElement('div');
    title.className = 'library-card-title';
    title.textContent = doc.doc_name || 'Document';

    const meta = document.createElement('div');
    meta.className = 'library-card-meta';
    meta.textContent = `${LANG_SHORT[doc.language] || 'EN'} · ${doc.pages || 0} pages · ${doc.chunks || 0} passages`;

    info.append(title, meta);
    card.append(icon, info);

    const openCard = () => {
        state.selected = new Set([doc.doc_id]);
        showChatView();
    };
    card.addEventListener('click', openCard);
    card.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            openCard();
        }
    });
    return card;
}

function renderLandingLibrary() {
    const count = state.documents.length;
    els.fileCount.textContent = state.user
        ? `${count} document${count === 1 ? '' : 's'} ready`
        : 'Sign in to get started';

    if (!count) {
        els.landingLibrary.classList.add('hidden');
        return;
    }

    els.landingLibrary.classList.remove('hidden');
    els.landingFiles.replaceChildren();

    let pages = 0;
    let chunks = 0;

    for (const doc of state.documents) {
        pages += Number(doc.pages) || 0;
        chunks += Number(doc.chunks) || 0;
        els.landingFiles.append(makeLibraryCard(doc));
    }

    els.libraryStats.textContent = `${count} document${count === 1 ? '' : 's'} · ${pages} pages · ${chunks} indexed passages`;
    els.libraryHint.textContent = 'Select documents in your workspace to search them.';
}

function renderUploadLibrary() {
    if (!els.uploadLibrary) {
        return;
    }
    const count = state.documents.length;
    els.uploadLibrary.classList.toggle('hidden', !count);
    els.uploadLibraryFiles.replaceChildren();
    if (!count) {
        els.uploadLibraryStats.textContent = '';
        return;
    }

    let pages = 0;
    let chunks = 0;
    for (const doc of state.documents) {
        pages += Number(doc.pages) || 0;
        chunks += Number(doc.chunks) || 0;
        els.uploadLibraryFiles.append(makeLibraryCard(doc));
    }
    els.uploadLibraryStats.textContent = `${count} document${count === 1 ? '' : 's'} · ${pages} pages · ${chunks} indexed passages`;
}

function renderDocuments() {
    els.documentList.replaceChildren();

    if (!state.documents.length) {
        const empty = document.createElement('div');
        empty.className = 'doc-empty';
        empty.textContent = 'No documents yet. Add a PDF to get started.';
        els.documentList.append(empty);
        updateSelectionUI();
        return;
    }

    for (const doc of state.documents) {
        const item = document.createElement('div');
        item.className = 'doc-item';

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.id = `doc-${doc.doc_id}`;
        checkbox.checked = state.selected.has(doc.doc_id);
        checkbox.addEventListener('change', () => {
            if (checkbox.checked) {
                state.selected.add(doc.doc_id);
            } else {
                state.selected.delete(doc.doc_id);
            }
            updateSelectionUI();
            renderDocChips();
        });

        const copy = document.createElement('label');
        copy.className = 'doc-copy';
        copy.htmlFor = checkbox.id;

        const name = document.createElement('div');
        name.className = 'doc-name';
        name.textContent = doc.doc_name || 'Document';

        const meta = document.createElement('div');
        meta.className = 'doc-meta';
        meta.textContent = `${LANG_SHORT[doc.language] || 'EN'} · ${doc.pages || 0} pages · ${doc.chunks || 0} passages`;

        copy.append(name, meta);

        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'doc-remove';
        remove.title = `Remove ${doc.doc_name || 'document'}`;
        remove.setAttribute('aria-label', `Remove ${doc.doc_name || 'document'}`);
        remove.innerHTML = TRASH_SVG;
        remove.addEventListener('click', (event) => {
            event.preventDefault();
            event.stopPropagation();
            removeDocument(doc);
        });

        item.append(checkbox, copy, remove);
        els.documentList.append(item);
    }

    updateSelectionUI();
}

function renderDocChips() {
    els.docChips.replaceChildren();

    if (!state.documents.length) {
        const empty = document.createElement('span');
        empty.className = 'doc-bar-hint';
        empty.textContent = 'No documents in this workspace.';
        els.docChips.append(empty);
        return;
    }

    for (const doc of state.documents) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = `doc-chip${state.selected.has(doc.doc_id) ? ' selected' : ''}`;
        chip.title = `${doc.doc_name || 'Document'} — click to include or exclude`;
        chip.setAttribute('aria-pressed', state.selected.has(doc.doc_id) ? 'true' : 'false');

        const dot = document.createElement('span');
        dot.className = 'chip-dot';
        dot.textContent = state.selected.has(doc.doc_id) ? '✓' : '';

        const name = document.createElement('span');
        name.className = 'chip-name';
        name.textContent = doc.doc_name || 'Document';

        const meta = document.createElement('span');
        meta.className = 'chip-meta';
        meta.textContent = `${LANG_SHORT[doc.language] || 'EN'} · ${doc.pages || 0} pp`;

        chip.append(dot, name, meta);
        chip.addEventListener('click', () => {
            if (state.selected.has(doc.doc_id)) {
                state.selected.delete(doc.doc_id);
            } else {
                state.selected.add(doc.doc_id);
            }
            renderDocuments();
            renderDocChips();
        });

        els.docChips.append(chip);
    }
}

function updateSelectionUI() {
    const docs = selectedDocuments();
    const chunks = docs.reduce((total, doc) => total + (Number(doc.chunks) || 0), 0);
    const pages = docs.reduce((total, doc) => total + (Number(doc.pages) || 0), 0);
    const allSelected = state.documents.length > 0 && state.selected.size === state.documents.length;

    els.docStats.textContent = `${docs.length} document${docs.length === 1 ? '' : 's'} · ${chunks} passages · ${pages} pages`;
    els.selectAll.textContent = allSelected ? 'None' : 'All';
    els.selectAll.disabled = !state.documents.length;
    if (els.selectAllChips) {
        els.selectAllChips.textContent = allSelected ? 'None' : 'All';
        els.selectAllChips.disabled = !state.documents.length;
    }
    updateComposer();
}

function assistantHead() {
    const head = document.createElement('div');
    head.className = 'assistant-head';

    const mark = document.createElement('div');
    mark.className = 'assistant-mark';
    mark.innerHTML = SCALES_SVG;

    const name = document.createElement('div');
    name.className = 'assistant-name';
    name.textContent = 'Legal Decode';

    head.append(mark, name);
    return head;
}

function appendRichText(container, text, message) {
    const parts = String(text || '').split(/(\[\d{1,2}\])/g);
    for (const part of parts) {
        const match = part.match(/^\[(\d{1,2})\]$/);
        if (match) {
            const citation = document.createElement('button');
            citation.type = 'button';
            citation.className = 'citation';
            citation.textContent = part;
            citation.title = `Open source ${match[1]}`;
            citation.addEventListener('click', () => focusSource(message.id, Number(match[1])));
            container.append(citation);
            continue;
        }

        const pieces = part.split(/(\*\*[^*]+\*\*)/g);
        for (const piece of pieces) {
            if (!piece) {
                continue;
            }
            const bold = piece.match(/^\*\*([^*]+)\*\*$/);
            if (bold) {
                const strong = document.createElement('strong');
                strong.textContent = bold[1];
                container.append(strong);
            } else {
                container.append(document.createTextNode(piece));
            }
        }
    }
}

function renderBriefingBody(container, text, message) {
    const lines = String(text || '').split('\n');
    let list = null;

    for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
            list = null;
            continue;
        }

        if (line.startsWith('#')) {
            const heading = document.createElement('h3');
            heading.className = 'briefing-heading';
            appendRichText(heading, line.replace(/^#+\s*/, ''), message);
            container.append(heading);
            list = null;
            continue;
        }

        if (/^[-*]\s+/.test(line) || /^\d+\.\s+/.test(line)) {
            if (!list) {
                list = document.createElement('ul');
                list.className = 'briefing-list';
                container.append(list);
            }
            const item = document.createElement('li');
            appendRichText(item, line.replace(/^([-*]|\d+\.)\s+/, ''), message);
            list.append(item);
            continue;
        }

        const paragraph = document.createElement('p');
        paragraph.className = 'briefing-para';
        appendRichText(paragraph, line, message);
        container.append(paragraph);
        list = null;
    }
}

function sourceDomId(messageId, index) {
    return `${messageId}-source-${index}`;
}

function focusSource(messageId, index) {
    const target = document.getElementById(sourceDomId(messageId, index));
    if (!target) {
        return;
    }
    const details = target.closest('details');
    if (details) {
        details.open = true;
    }
    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    target.classList.remove('flash');
    void target.offsetWidth;
    target.classList.add('flash');
    setTimeout(() => target.classList.remove('flash'), 1500);
}

function createSources(message) {
    const sources = message.sources || [];
    if (!sources.length) {
        return null;
    }

    const details = document.createElement('details');
    details.className = 'sources';

    const summary = document.createElement('summary');
    summary.textContent = `Sources · ${sources.length} passage${sources.length === 1 ? '' : 's'}`;
    details.append(summary);

    const list = document.createElement('div');
    list.className = 'source-list';

    for (const source of sources) {
        const card = document.createElement('div');
        card.className = 'source-card';
        card.id = sourceDomId(message.id, source.index);

        const head = document.createElement('div');
        head.className = 'source-head';

        const title = document.createElement('span');
        title.textContent = `[${source.index}] ${source.doc_name || 'Document'} · page ${source.page ?? '?'}`;

        const section = document.createElement('span');
        section.className = 'source-section';
        section.textContent = source.section || '';

        head.append(title, section);

        const snippet = document.createElement('p');
        snippet.className = 'source-snippet';
        snippet.textContent = source.snippet || '';

        card.append(head, snippet);
        list.append(card);
    }

    details.append(list);
    return details;
}

function verificationBadge(message) {
    if (message.refused) {
        const badge = document.createElement('div');
        badge.className = 'badge warn';
        badge.textContent = 'No supporting passage found';
        return badge;
    }
    if (message.verified === false) {
        const badge = document.createElement('div');
        badge.className = 'badge warn';
        badge.textContent = 'Unverified — check the citations';
        return badge;
    }
    if (message.verified && (message.sources || []).length) {
        const badge = document.createElement('div');
        badge.className = 'badge ok';
        badge.innerHTML = '<span class="dot"></span>';
        badge.append(
            document.createTextNode(
                message.cross_language
                    ? 'Citations checked · cross-language answer'
                    : 'Citations checked'
            )
        );
        return badge;
    }
    return null;
}

function createBriefingBubble(message) {
    const bubble = document.createElement('div');
    bubble.className = 'bubble briefing-bubble';
    bubble.append(assistantHead());

    if (message.thinking) {
        const line = document.createElement('div');
        line.className = 'thinking-line';

        const dots = document.createElement('span');
        dots.className = 'dots';
        dots.innerHTML = '<span></span><span></span><span></span>';

        const text = document.createElement('span');
        text.textContent = 'Reading the documents and preparing your briefing…';

        line.append(dots, text);
        bubble.append(line);
        return bubble;
    }

    const titleRow = document.createElement('div');
    titleRow.className = 'briefing-title-row';

    const title = document.createElement('div');
    title.className = 'briefing-title';
    title.textContent = 'Your briefing';

    const language = document.createElement('span');
    language.className = 'briefing-language';
    language.textContent = LANG_LABELS[message.language] || 'English';

    titleRow.append(title, language);
    bubble.append(titleRow);

    const body = document.createElement('div');
    body.className = 'briefing-body';
    renderBriefingBody(body, message.content || '', message);
    bubble.append(body);

    const badge = verificationBadge(message);
    if (badge) {
        bubble.append(badge);
    }

    const sources = createSources(message);
    if (sources) {
        bubble.append(sources);
    }

    const note = document.createElement('div');
    note.className = 'answer-note';
    note.textContent = 'Briefing generated from the selected passages. Always check the cited text before acting.';
    bubble.append(note);

    return bubble;
}

function createAssistantBubble(message) {
    if (message.briefing) {
        return createBriefingBubble(message);
    }

    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.append(assistantHead());

    if (message.thinking) {
        const line = document.createElement('div');
        line.className = 'thinking-line';

        const dots = document.createElement('span');
        dots.className = 'dots';
        dots.innerHTML = '<span></span><span></span><span></span>';

        const text = document.createElement('span');
        text.textContent = 'Retrieving passages and checking citations…';

        line.append(dots, text);
        bubble.append(line);
        return bubble;
    }

    const answer = document.createElement('div');
    answer.className = 'answer-text';
    appendRichText(answer, message.content || '', message);
    bubble.append(answer);

    if (message.error) {
        const badge = document.createElement('div');
        badge.className = 'badge warn';
        badge.textContent = 'Request failed';
        bubble.append(badge);
        return bubble;
    }

    const badge = verificationBadge(message);
    if (badge) {
        bubble.append(badge);
    }

    const sources = createSources(message);
    if (sources) {
        bubble.append(sources);
    }

    if (message.backend) {
        const note = document.createElement('div');
        note.className = 'answer-note';
        const count = (message.sources || []).length;
        const language = LANG_LABELS[message.language] || 'English';
        note.textContent = `Generated with ${message.backend} · ${count} source passage${count === 1 ? '' : 's'} · ${language}`;
        bubble.append(note);
    }

    return bubble;
}

function renderMessages() {
    els.messages.replaceChildren();

    for (const message of state.messages) {
        const row = document.createElement('div');
        row.className = `message ${message.role}${message.briefing ? ' briefing-row' : ''}`;

        if (message.role === 'assistant') {
            row.append(createAssistantBubble(message));
        } else {
            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            bubble.textContent = message.content || '';
            row.append(bubble);
        }

        els.messages.append(row);
    }
}

function renderAll() {
    renderBackend();
    renderDocuments();
    renderDocChips();
    renderLandingLibrary();
    renderUploadLibrary();
    renderMessages();

    els.emptyState.classList.toggle('hidden', state.messages.length > 0);
    updateUserLabels();
    updateComposer();
}

/* ------------------------------------------------------------------ */
/* Data actions                                                        */
/* ------------------------------------------------------------------ */
async function loadState() {
    const data = await api('/api/state');
    state.documents = Array.isArray(data.documents) ? data.documents : [];
    state.backend = data.backend || state.backend;
    if (data.user) {
        state.user = { ...state.user, ...data.user };
        state.language = data.user.preferred_language || state.language;
    }
    syncLanguageSelects();

    const validIds = new Set(state.documents.map((doc) => doc.doc_id));
    if (!state.initialized) {
        state.selected = new Set(validIds);
        state.initialized = true;
    } else {
        state.selected = new Set(
            [...state.selected].filter((id) => validIds.has(id))
        );
    }
}

async function uploadFiles(fileList) {
    if (!state.user) {
        toast('Sign in to upload and analyse documents.', 'warn');
        showAuth('signup');
        return;
    }
    const files = Array.from(fileList || []).filter(
        (file) => file && (/\.pdf$/i.test(file.name) || file.type === 'application/pdf'),
    );

    if (!files.length) {
        toast('Please choose PDF files.', 'warn');
        return;
    }
    if (state.uploading) {
        return;
    }

    state.uploading = true;
    updateComposer();
    setStatus('Indexing…', true);
    showLoadingOverlay(
        files.length > 1 ? `Indexing ${files.length} documents…` : 'Reading your document…',
        files[0].name,
    );
    await nextPaint();
    let uploadedAny = false;

    try {
        for (let index = 0; index < files.length; index += 1) {
            const file = files[index];
            updateLoadingOverlay(
                `Indexing ${index + 1} of ${files.length}…`,
                `${file.name} — extracting text and building the index.`,
            );
            showUploadProgress(`Indexing ${index + 1} of ${files.length}: ${file.name}`);

            const form = new FormData();
            form.append('file', file);
            const data = await api('/api/upload', { method: 'POST', body: form });

            if (data && data.document && data.document.doc_id) {
                uploadedAny = true;
                state.selected.add(data.document.doc_id);
                toast(`${data.document.doc_name || file.name} ${data.created ? 'indexed' : 'already indexed'}.`);
            }

            await loadState();
            renderAll();
        }
    } catch (error) {
        toast(error.message || 'Upload failed.', 'error');
    } finally {
        state.uploading = false;
        hideLoadingOverlay();
        hideUploadProgress();
        els.fileInput.value = '';
        els.landingFileInput.value = '';
        els.uploadViewInput.value = '';
        setStatus('Ready');
        await loadState().catch(() => {});
        renderAll();

        if (uploadedAny && state.documents.length) {
            state.messages = state.messages.filter((message) => !message.briefing);
            if (state.view === 'chat') {
                renderAll();
                generateBriefing({ refresh: true, silent: true });
            } else {
                // From the upload page: open the workspace and its first briefing.
                state.messages = [];
                showChatView();
            }
        } else if (state.view === 'upload') {
            showUploadView();
        }
    }
}

async function removeDocument(doc) {
    const name = doc.doc_name || 'this document';
    if (!window.confirm(`Remove "${name}" and its index? This cannot be undone.`)) {
        return;
    }

    try {
        await api(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: 'DELETE' });
        state.selected.delete(doc.doc_id);
        state.messages = state.messages.filter((message) => !message.briefing);
        toast('Document removed.');
        await loadState();
        renderAll();

        if (!state.documents.length) {
            showUploadView();
        }
    } catch (error) {
        toast(error.message || 'Could not remove the document.', 'error');
    }
}

async function askQuestion(question) {
    const text = String(question || '').trim();
    if (!text || state.busy) {
        return;
    }
    if (!state.selected.size) {
        toast('Select at least one document first.', 'warn');
        return;
    }

    state.busy = true;
    const userMessage = { id: nextMessageId(), role: 'user', content: text };
    const thinkingMessage = { id: nextMessageId(), role: 'assistant', thinking: true };

    state.messages.push(userMessage, thinkingMessage);
    els.questionInput.value = '';
    autoResize();
    renderAll();
    setStatus('Searching…', true);
    scrollToBottom();

    try {
        const result = await api('/api/ask', {
            method: 'POST',
            body: JSON.stringify({
                question: text,
                doc_ids: [...state.selected],
                language: state.language,
            }),
        });

        const assistantMessage = {
            id: thinkingMessage.id,
            role: 'assistant',
            content: result.answer || '',
            sources: result.sources || [],
            verified: Boolean(result.verified),
            refused: Boolean(result.refused),
            backend: result.backend || '',
            language: result.language || state.language,
            cross_language: Boolean(result.cross_language),
            thinking: false,
        };

        replaceMessage(thinkingMessage.id, assistantMessage);
        setStatus('Ready');
    } catch (error) {
        replaceMessage(thinkingMessage.id, {
            id: thinkingMessage.id,
            role: 'assistant',
            content: error.message || 'Something went wrong while answering.',
            error: true,
        });
        setStatus('Ready');
        toast(error.message || 'Could not get an answer.', 'error');
    } finally {
        state.busy = false;
        renderAll();
        scrollToBottom();
        els.questionInput.focus();
    }
}

async function generateBriefing({ refresh = false, silent = false } = {}) {
    if (!state.user) {
        return;
    }
    if (!state.selected.size) {
        if (!silent) {
            toast('Select at least one document first.', 'warn');
        }
        return;
    }
    if (state.briefingBusy || state.uploading) {
        return;
    }

    state.briefingBusy = true;
    const thinking = { id: 'briefing', role: 'assistant', briefing: true, thinking: true };
    state.messages = state.messages.filter((message) => !message.briefing);
    state.messages.unshift(thinking);
    renderAll();
    setStatus('Preparing briefing…', true);
    if (state.view === 'chat') {
        scrollToBottom();
    }

    try {
        const result = await api('/api/summarize', {
            method: 'POST',
            body: JSON.stringify({
                doc_ids: [...state.selected],
                language: state.language,
                refresh: Boolean(refresh),
            }),
        });
        const briefing = {
            id: 'briefing',
            role: 'assistant',
            briefing: true,
            content: result.content || result.answer || '',
            sources: result.sources || [],
            verified: Boolean(result.verified),
            refused: Boolean(result.refused),
            language: result.language || state.language,
            cross_language: Boolean(result.cross_language),
            thinking: false,
        };
        state.messages = state.messages.filter((message) => !message.briefing);
        state.messages.unshift(briefing);
        setStatus('Ready');
    } catch (error) {
        const failed = {
            id: 'briefing',
            role: 'assistant',
            briefing: true,
            content: error.message || 'The briefing could not be generated.',
            error: true,
            language: state.language,
        };
        state.messages = state.messages.filter((message) => !message.briefing);
        state.messages.unshift(failed);
        setStatus('Ready');
        toast(error.message || 'Could not generate the briefing.', 'error');
    } finally {
        state.briefingBusy = false;
        renderAll();
        if (state.view === 'chat') {
            scrollToBottom();
        }
    }
}

function replaceMessage(id, replacement) {
    const index = state.messages.findIndex((message) => message.id === id);
    if (index >= 0) {
        state.messages.splice(index, 1, replacement);
    } else {
        state.messages.push(replacement);
    }
}

/* ------------------------------------------------------------------ */
/* Language                                                            */
/* ------------------------------------------------------------------ */
async function applyLanguage(code) {
    if (!LANG_LABELS[code]) {
        return;
    }
    state.language = code;
    syncLanguageSelects();
    updateComposer();

    if (!state.user) {
        return;
    }

    state.user.preferred_language = code;
    try {
        await api('/api/auth/me', {
            method: 'PATCH',
            body: JSON.stringify({ preferred_language: code }),
        });
        toast(`Answers will be in ${LANG_LABELS[code]}.`);
    } catch (error) {
        toast(error.message || 'Could not save the language preference.', 'error');
    }

    if (state.messages.some((message) => message.briefing) && state.selected.size) {
        generateBriefing({ refresh: true, silent: true });
    }
}

/* ------------------------------------------------------------------ */
/* Events                                                              */
/* ------------------------------------------------------------------ */
function toggleAllDocuments() {
    const allSelected = state.documents.length > 0 && state.selected.size === state.documents.length;
    state.selected = allSelected
        ? new Set()
        : new Set(state.documents.map((doc) => doc.doc_id));
    renderDocuments();
    renderDocChips();
}

function bindEvents() {
    document.querySelectorAll('.auth-tab').forEach((button) => {
        button.addEventListener('click', () => setAuthTab(button.dataset.authTab));
    });
    els.loginForm.addEventListener('submit', handleLogin);
    els.signupForm.addEventListener('submit', handleSignup);
    document.querySelectorAll('.logout-btn').forEach((button) => {
        button.addEventListener('click', handleLogout);
    });

    document.querySelectorAll('.lang-select').forEach((select) => {
        select.addEventListener('change', () => applyLanguage(select.value));
    });

    els.landingFileInput.addEventListener('change', () => uploadFiles(els.landingFileInput.files));
    els.uploadViewInput.addEventListener('change', () => uploadFiles(els.uploadViewInput.files));
    els.fileInput.addEventListener('change', () => uploadFiles(els.fileInput.files));
    els.topContinue.addEventListener('click', openWorkspaceOrUpload);
    els.startResearchBtn.addEventListener('click', () => {
        if (state.user) {
            openWorkspaceOrUpload();
        } else {
            showAuth('signup');
        }
    });
    els.addDocumentsBtn.addEventListener('click', () => {
        if (state.user) {
            showUploadView();
        } else {
            showAuth('signup');
        }
    });
    els.viewLibraryBtn.addEventListener('click', showChatView);

    if (els.guestSignInBtn) {
        els.guestSignInBtn.addEventListener('click', () => showAuth('login'));
    }
    if (els.guestSignUpBtn) {
        els.guestSignUpBtn.addEventListener('click', () => showAuth('signup'));
    }
    if (els.authBackBtn) {
        els.authBackBtn.addEventListener('click', showGuestLanding);
    }
    els.landingUpload.addEventListener('click', (event) => {
        if (!state.user) {
            event.preventDefault();
            showAuth('signup');
        }
    });

    els.askForm.addEventListener('submit', (event) => {
        event.preventDefault();
        if (canSend()) {
            askQuestion(els.questionInput.value);
        }
    });

    els.questionInput.addEventListener('input', () => {
        autoResize();
        updateSendButton();
    });

    els.questionInput.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            if (canSend()) {
                els.askForm.requestSubmit();
            }
        }
    });

    [els.uploadZone, els.landingUpload, els.uploadViewZone].forEach((zone) => {
        zone.addEventListener('dragover', (event) => {
            event.preventDefault();
            zone.classList.add('dragover');
        });
        zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
        zone.addEventListener('drop', (event) => {
            event.preventDefault();
            zone.classList.remove('dragover');
            uploadFiles(event.dataTransfer.files);
        });
    });

    window.addEventListener('dragover', (event) => event.preventDefault());
    window.addEventListener('drop', (event) => event.preventDefault());

    els.selectAll.addEventListener('click', toggleAllDocuments);
    els.selectAllChips.addEventListener('click', toggleAllDocuments);

    if (els.briefingBtn) {
        els.briefingBtn.addEventListener('click', () => generateBriefing({ refresh: true }));
    }

    els.quickPrompts.addEventListener('click', (event) => {
        const button = event.target.closest('button[data-prompt]');
        if (!button) {
            return;
        }
        if (!state.selected.size) {
            toast('Select at least one document first.', 'warn');
            return;
        }
        askQuestion(button.dataset.prompt || '');
    });

    els.menuBtn.addEventListener('click', openSidebar);
    els.sidebarBackdrop.addEventListener('click', closeSidebar);

    document.querySelectorAll('.dcite').forEach((button) => {
        button.addEventListener('click', () => {
            scheduleQuote(Number(button.dataset.quote));
        });
    });

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') {
            closeSidebar();
        }
    });
}

async function init() {
    bindEvents();
    scheduleQuote(0);
    syncLanguageSelects();
    autoResize();

    let session = null;
    try {
        const data = await api('/api/auth/me');
        session = data.user;
    } catch {
        session = null;
    }

    els.bootScreen.classList.add('hidden');
    state.booted = true;

    if (!session) {
        showGuestLanding();
        return;
    }

    state.user = session;
    state.language = session.preferred_language || 'en';
    syncLanguageSelects();
    showApp();
    showUploadView();

    try {
        await loadState();
        renderAll();
    } catch (error) {
        setStatus('Offline');
        toast(error.message || 'Could not connect to Legal Decode.', 'error');
        showUploadView();
    }
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
