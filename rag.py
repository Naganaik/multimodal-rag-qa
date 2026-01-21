import os
import pickle

import faiss
import google.generativeai as genai
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found! Please add it in .env file.")

genai.configure(api_key=GEMINI_API_KEY)

INDEX_DIR = "index"
MODEL = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ Load FAISS and chunks
index = faiss.read_index(f"{INDEX_DIR}/faiss.index")

with open(f"{INDEX_DIR}/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)


def retrieve(query, top_k=4):
    query_emb = MODEL.encode([query])
    distances, indices = index.search(query_emb, top_k)

    results = []
    for idx in indices[0]:
        results.append(chunks[idx])

    return results


def generate_answer(query):
    results = retrieve(query, top_k=4)

    context = "\n\n".join([f"(Page {r['page']}) {r['text']}" for r in results])

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not available, say: Not available in the document.

Context:
{context}

Question: {query}

Answer in simple English with citations like (Page X).
"""

    # ✅ Working model from your list
    model = genai.GenerativeModel("models/gemini-2.5-flash")

    response = model.generate_content(prompt)
    return response.text
