import pickle

import faiss
from sentence_transformers import SentenceTransformer

INDEX_FILE = "index/faiss.index"
CHUNKS_FILE = "index/chunks.pkl"

# Same model used for embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

def load_faiss_index():
    return faiss.read_index(INDEX_FILE)

def load_chunks():
    with open(CHUNKS_FILE, "rb") as f:
        return pickle.load(f)

def retrieve(query, index, chunks, top_k=5):
    q_emb = model.encode([query])
    distances, indices = index.search(q_emb, top_k)

    results = []
    for idx in indices[0]:
        if idx == -1:
            continue

        chunk = chunks[idx]

        # chunk could be dict OR string
        if isinstance(chunk, dict):
            text = chunk.get("text", "")
            page = chunk.get("page", "NA")
        else:
            text = str(chunk)
            page = "NA"

        results.append((page, text))
    return results

if __name__ == "__main__":
    print("✅ RAG CLI Started (FAISS + Chunks Loaded)")
    index = load_faiss_index()
    chunks = load_chunks()

    while True:
        query = input("\n🟦 Ask a question (type 'exit' to stop): ")
        if query.lower() == "exit":
            break

        results = retrieve(query, index, chunks)

        print("\n✅ Retrieved Context (Top 5):")
        for i, (page, text) in enumerate(results, start=1):
            print(f"\n[{i}] Page: {page}")
            print(text[:500])
