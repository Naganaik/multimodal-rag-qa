import os
import pickle
import time

import faiss
import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ---------------------------
# ✅ CONFIG
# ---------------------------
st.set_page_config(
    page_title="DocIntel AI • Multi-Modal RAG",
    page_icon="📘",
    layout="wide",
)

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

INDEX_FILE = "index/faiss.index"
CHUNKS_FILE = "index/chunks.pkl"

# ---------------------------
# ✅ MODELS
# ---------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

if API_KEY:
    genai.configure(api_key=API_KEY)
    llm = genai.GenerativeModel("models/gemini-flash-latest")
else:
    llm = None

# ---------------------------
# ✅ LOADERS
# ---------------------------
@st.cache_resource
def load_index():
    return faiss.read_index(INDEX_FILE)

@st.cache_data
def load_chunks():
    with open(CHUNKS_FILE, "rb") as f:
        return pickle.load(f)

def retrieve(query, index, chunks, top_k=5):
    q_emb = embed_model.encode([query])
    D, I = index.search(q_emb, top_k)

    results = []
    for rank, idx in enumerate(I[0], start=1):
        if idx == -1:
            continue

        chunk = chunks[idx]
        if isinstance(chunk, dict):
            text = chunk.get("text", "")
            page = chunk.get("page", "NA")
        else:
            text = str(chunk)
            page = "NA"

        results.append(
            {
                "rank": rank,
                "page": page,
                "text": text.strip(),
            }
        )
    return results

def build_prompt(question, contexts):
    pages = []
    ctx = ""
    for c in contexts:
        pages.append(str(c["page"]))
        ctx += f"\n[PAGE {c['page']}]\n{c['text']}\n"

    prompt = f"""
You are a reliable Document QA assistant.

Rules:
- Answer ONLY using the given CONTEXT.
- If answer is not present, say: "Not found in the provided document context."
- Keep answer short, structured, and clear.
- Add a final line: Sources: Page X, Page Y

QUESTION:
{question}

CONTEXT:
{ctx}
"""
    return prompt, sorted(set(pages), key=lambda x: (x.isdigit(), int(x) if x.isdigit() else 999999))

def pretty_pages(pages):
    # Show pages nicely like: 1, 2, 5
    return ", ".join([f"Page {p}" for p in pages if p != "NA"]) if pages else "N/A"

# ---------------------------
# ✅ STYLES (Creative UI)
# ---------------------------
st.markdown(
    """
<style>
/* Global */
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
h1, h2, h3 {letter-spacing: -0.5px;}

/* Title banner */
.hero {
    background: linear-gradient(90deg, rgba(79,70,229,0.12), rgba(16,185,129,0.12));
    border: 1px solid rgba(255,255,255,0.10);
    padding: 18px 18px;
    border-radius: 18px;
    margin-bottom: 14px;
}
.hero-title {
    font-size: 28px;
    font-weight: 800;
    margin: 0;
}
.hero-subtitle {
    margin-top: 4px;
    opacity: 0.85;
    font-size: 14px;
}

/* Cards */
.card {
    border-radius: 18px;
    padding: 14px 14px;
    border: 1px solid rgba(255,255,255,0.08);
    background: rgba(255,255,255,0.03);
}
.small-muted {opacity: 0.72; font-size: 12px;}
.chip {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    font-size: 12px;
    border: 1px solid rgba(255,255,255,0.10);
    background: rgba(255,255,255,0.04);
    margin-right: 6px;
    margin-bottom: 6px;
}

/* Chat bubbles */
.user-bubble {
    background: rgba(79,70,229,0.18);
    border: 1px solid rgba(79,70,229,0.25);
    padding: 12px 14px;
    border-radius: 18px;
}
.bot-bubble {
    background: rgba(16,185,129,0.16);
    border: 1px solid rgba(16,185,129,0.22);
    padding: 12px 14px;
    border-radius: 18px;
}

/* Context block */
.context-box {
    border-left: 3px solid rgba(255,255,255,0.18);
    padding-left: 10px;
    margin-top: 6px;
}

/* Buttons */
.stButton button {
    border-radius: 14px !important;
    padding: 10px 14px !important;
    font-weight: 700 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------
# ✅ SIDEBAR (Controls)
# ---------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Top-K Retrieval", min_value=3, max_value=10, value=5, step=1)
    show_context = st.checkbox("Show Retrieved Context", value=True)
    show_only_top = st.checkbox("Compact Mode (Top 3 only)", value=False)

    st.markdown("---")
    st.markdown("### 📌 Project Info")
    st.write("**Multi-Modal Document Intelligence (RAG)**")
    st.write("Embeddings: `all-MiniLM-L6-v2`")
    st.write("Vector DB: `FAISS`")
    st.write("LLM: `Gemini Flash Latest` ✅")

    st.markdown("---")
    st.caption("✨ Tip: Ask questions about charts/tables too. OCR helps even on scanned pages.")

# ---------------------------
# ✅ HEADER
# ---------------------------
st.markdown(
    """
<div class="hero">
  <div class="hero-title">📘 DocIntel AI — Multi-Modal RAG QA</div>
  <div class="hero-subtitle">
    Ask questions from complex documents (text + scanned OCR). Get grounded answers with citations.
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------
# ✅ SESSION STATE (Chat)
# ---------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------
# ✅ MAIN LAYOUT
# ---------------------------
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown("### 💬 Chat")
    user_query = st.text_input("Ask your question (e.g., “What is the document about?”)", key="user_input")

    colA, colB = st.columns([0.25, 0.75])
    with colA:
        ask_btn = st.button("🚀 Ask")
    with colB:
        clear_btn = st.button("🧹 Clear Chat")

    if clear_btn:
        st.session_state.history = []
        st.rerun()

    # Show chat history
    for msg in st.session_state.history:
        if msg["role"] == "user":
            st.markdown(f"<div class='user-bubble'><b>🧑 You:</b><br>{msg['text']}</div>", unsafe_allow_html=True)
            st.write("")
        else:
            st.markdown(f"<div class='bot-bubble'><b>🤖 DocIntel:</b><br>{msg['text']}</div>", unsafe_allow_html=True)
            if msg.get("sources"):
                st.markdown("**Sources:** " + " • ".join([f"`Page {p}`" for p in msg["sources"] if p != "NA"]))
            st.write("")

    if ask_btn and user_query.strip():
        # add user message
        st.session_state.history.append({"role": "user", "text": user_query.strip()})

        # load index/chunks
        index = load_index()
        chunks = load_chunks()

        start = time.time()
        contexts = retrieve(user_query, index, chunks, top_k=top_k)
        prompt, pages = build_prompt(user_query, contexts)

        # generate
        if llm is None:
            bot_text = "❌ GOOGLE_API_KEY not found in .env file."
            st.session_state.history.append({"role": "bot", "text": bot_text, "sources": []})
        else:
            with st.spinner("Thinking with Gemini..."):
                resp = llm.generate_content(prompt)
            end = time.time()

            bot_text = resp.text.strip()
            st.session_state.history.append(
                {
                    "role": "bot",
                    "text": bot_text,
                    "sources": pages,
                    "latency": round(end - start, 2),
                }
            )
        st.rerun()

with right:
    st.markdown("### 🧾 Evidence Panel")
    st.markdown(
        "<div class='card'><b>🔍 Retrieved Evidence</b><div class='small-muted'>The system searches the most relevant chunks and uses them as grounded context.</div></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    # Show latest retrieval contexts for last question
    if len(st.session_state.history) > 0:
        last_user = None
        for m in reversed(st.session_state.history):
            if m["role"] == "user":
                last_user = m["text"]
                break

        if last_user:
            index = load_index()
            chunks = load_chunks()
            contexts = retrieve(last_user, index, chunks, top_k=top_k)

            if show_only_top:
                contexts = contexts[:3]

            # page chips
            pages = sorted(set([str(c["page"]) for c in contexts]))
            st.markdown("**📌 Pages touched:**")
            if pages:
                chips = "".join([f"<span class='chip'>Page {p}</span>" for p in pages if p != "NA"])
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("No pages found.")

            st.write("")

            if show_context:
                for c in contexts:
                    st.markdown(
                        f"""
<div class="card">
  <div><b>#{c["rank"]}</b> • <span class="chip">Page {c["page"]}</span></div>
  <div class="context-box small-muted">{c["text"][:550].replace("\n","<br>")}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )
                    st.write("")
        else:
            st.info("Ask a question to see retrieved context here ✅")
    else:
        st.info("Ask your first question to start ✅")

st.markdown("---")
st.caption("✅ Built for Big AIR Lab Candidate Assignment • Multi-Modal RAG • Streamlit + FAISS + Gemini")
