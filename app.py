"""
app.py — LexAI Legal Q&A — Streamlit frontend
"""

import os
import time
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="LexAI · Legal Q&A",
    page_icon="⚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

:root {
    --bg:        #0D0F12;
    --surface:   #161A20;
    --surface2:  #1E2329;
    --border:    #2E3540;
    --border-lt: #3D4756;
    --text:      #E8EDF3;
    --text-mute: #7A8899;
    --gold:      #C9962A;
    --gold-lt:   #E8B84B;
    --gold-dim:  #6B4F15;
    --shadow:    rgba(0,0,0,0.4);
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: var(--bg) !important;
    font-family: 'IBM Plex Sans', sans-serif;
    color: var(--text);
}
.block-container { padding-top: 2rem !important; max-width: 1100px; }
#MainMenu, footer, header { visibility: hidden; }
h1,h2,h3 { font-family: 'Playfair Display', serif; color: var(--text); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--gold-lt) !important;
}
[data-testid="stSidebar"] .stMarkdown p { color: var(--text-mute) !important; }

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 1px dashed var(--border-lt) !important;
    border-radius: 6px !important;
}
[data-testid="stFileUploader"] * { color: var(--text) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--text-mute) !important; }

/* Buttons */
.stButton > button {
    background: var(--surface2) !important;
    color: var(--gold-lt) !important;
    border: 1px solid var(--gold-dim) !important;
    border-radius: 4px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: .78rem !important;
    letter-spacing: .07em !important;
    padding: .55rem 1.2rem !important;
    transition: all .18s ease !important;
}
.stButton > button:hover {
    background: var(--gold-dim) !important;
    border-color: var(--gold) !important;
}
.stButton > button[kind="primary"] {
    background: var(--gold) !important;
    color: #0D0F12 !important;
    border-color: var(--gold) !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover { background: var(--gold-lt) !important; }

/* Input box */
.stTextArea textarea {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1.5px solid var(--border-lt) !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: .95rem !important;
    caret-color: var(--gold-lt) !important;
    padding: .85rem 1rem !important;
    line-height: 1.6 !important;
}
.stTextArea textarea:focus {
    border-color: var(--gold) !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(201,150,42,0.2) !important;
    background: #1F242C !important;
}
.stTextArea textarea::placeholder { color: var(--text-mute) !important; opacity: 1 !important; }
.stTextArea label { display: none !important; }

/* Spinner */
.stSpinner > div { border-top-color: var(--gold) !important; }

/* Header */
.lex-header {
    display: flex;
    align-items: center;
    gap: 1.25rem;
    padding: 1.4rem 2rem;
    background: var(--surface);
    border-radius: 6px;
    border: 1px solid var(--border);
    border-left: 4px solid var(--gold);
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 24px var(--shadow);
}
.lex-logo { font-family: 'Playfair Display', serif; font-size: 2.2rem; color: var(--gold-lt); line-height: 1; }
.lex-title-block h1 { font-family: 'Playfair Display', serif; color: var(--text); margin: 0; font-size: 1.75rem; }
.lex-title-block p { font-family: 'IBM Plex Mono', monospace; color: var(--gold); font-size: .68rem; letter-spacing: .14em; margin: .2rem 0 0; text-transform: uppercase; }

/* Chat bubbles */
.label-user { text-align: right; font-family: 'IBM Plex Mono', monospace; font-size: .65rem; color: var(--text-mute); letter-spacing: .1em; text-transform: uppercase; margin-bottom: .25rem; }
.label-ai { font-family: 'IBM Plex Mono', monospace; font-size: .65rem; color: var(--gold); letter-spacing: .1em; text-transform: uppercase; margin-bottom: .25rem; }
.user-bubble {
    background: var(--surface2);
    color: var(--text);
    border-radius: 8px 8px 2px 8px;
    padding: .9rem 1.2rem;
    margin: .5rem 0 .5rem 5rem;
    border: 1px solid var(--border);
    border-right: 3px solid var(--gold-dim);
    font-size: .93rem;
    line-height: 1.6;
}
.assistant-bubble {
    background: var(--surface);
    color: var(--text);
    border-radius: 8px 8px 8px 2px;
    padding: 1.1rem 1.4rem;
    margin: .5rem 5rem .5rem 0;
    border: 1px solid var(--border);
    border-left: 3px solid var(--gold);
    font-size: .93rem;
    line-height: 1.75;
}

/* Input wrapper */
.input-wrapper {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.25rem 1rem;
    margin-bottom: 1.5rem;
}

/* Empty state */
.empty-state { text-align: center; padding: 3rem 2rem; color: var(--text-mute); }
.empty-state h3 { font-family: 'Playfair Display', serif; color: var(--text); font-size: 1.3rem; margin-bottom: .5rem; }
.empty-state p { font-size: .875rem; max-width: 400px; margin: 0 auto; line-height: 1.65; }

hr { border-color: var(--border) !important; margin: 1rem 0; }
.stAlert { background: var(--surface2) !important; border-color: var(--border) !important; color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "rag" not in st.session_state:
    from utils.rag_engine import LegalRAGEngine
    st.session_state.rag = LegalRAGEngine()

if "messages" not in st.session_state:
    st.session_state.messages = []

rag = st.session_state.rag

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## LexAI")
    st.markdown("*Legal Document Intelligence*")
    st.markdown("---")
    st.markdown("### Upload Documents")
    st.caption("Supported: PDF, TXT, MD")

    uploaded = st.file_uploader(
        "Drop files", type=["pdf", "txt", "md"],
        accept_multiple_files=True, label_visibility="collapsed",
    )

    if uploaded and st.button("Index Documents", use_container_width=True):
        with st.spinner("Parsing & embedding..."):
            tmp_paths = []
            for f in uploaded:
                suffix = Path(f.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(f.read())
                    tmp_paths.append(tmp.name)
            try:
                n = rag.index_files(tmp_paths)
                st.success(f"{len(uploaded)} file(s) indexed — {n} chunks")
            except Exception as e:
                st.error(f"Indexing failed: {e}")
            finally:
                for p in tmp_paths:
                    os.unlink(p)

    st.markdown("---")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Groq · LLaMA 3.3 70B\nEmbeddings: MiniLM-L6-v2")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="lex-header">
  <div class="lex-logo">⚖</div>
  <div class="lex-title-block">
    <h1>LexAI — Legal Document Q&amp;A</h1>
    <p>Groq · LLaMA 3.3 70B · Semantic Search</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Input (directly under header) ─────────────────────────────────────────────
question = st.text_area(
    "question",
    value="",
    placeholder="Ask a question about your legal documents...",
    height=100,
    label_visibility="collapsed",
)

col_ask, col_search = st.columns([3, 1])
ask_btn    = col_ask.button("Submit Query", type="primary", use_container_width=True)
search_btn = col_search.button("Similarity Search", use_container_width=True)

st.markdown("---")

# ── Chat history ───────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("""
<div class="empty-state">
  <h3>Upload legal documents to begin</h3>
  <p>Upload contracts, legislation, or any legal documents via the sidebar,
     then ask questions above.</p>
</div>
""", unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown('<div class="label-user">You</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="label-ai">LexAI Counsel</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="assistant-bubble">{msg["content"]}</div>', unsafe_allow_html=True)

# ── Handle query ───────────────────────────────────────────────────────────────
if ask_btn and question.strip():
    if not rag.has_index():
        st.warning("Upload and index documents first.")
    elif not os.getenv("GROQ_API_KEY"):
        st.warning("GROQ_API_KEY not found. Add it to your .env file.")
    else:
        st.session_state.messages.append({"role": "user", "content": question.strip()})
        with st.spinner("Consulting legal corpus..."):
            try:
                t0 = time.time()
                answer, sources = rag.query(question.strip())
                elapsed = round(time.time() - t0, 2)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"{answer}\n\n<small>*{elapsed}s · Groq LLaMA 3.3 70B*</small>",
                    "sources": sources,
                })
            except Exception as e:
                st.error(f"Query failed: {e}")
        st.rerun()

# ── Handle similarity search ───────────────────────────────────────────────────
if search_btn and question.strip():
    if not rag.has_index():
        st.warning("Upload and index documents first.")
    else:
        with st.spinner("Searching..."):
            results = rag.similarity_search(question.strip(), k=4)
        if results:
            st.markdown("#### Top Similar Passages")
            for r in results:
                st.markdown(f"""<div style="background:var(--surface2);border:1px solid var(--border);border-left:3px solid var(--gold-dim);border-radius:4px;padding:.7rem 1rem;margin:.4rem 0;font-size:.82rem;font-family:'IBM Plex Mono',monospace;color:var(--text-mute);line-height:1.55">
<span style="display:inline-block;background:var(--gold-dim);color:var(--gold-lt);font-size:.65rem;padding:.12rem .5rem;border-radius:3px;margin-bottom:.4rem;letter-spacing:.06em">{r['file']} · Page {r['page']} · score {r['score']}</span><br>
{r['snippet']}...</div>""", unsafe_allow_html=True)
        else:
            st.info("No similar passages found.")