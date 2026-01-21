# 📄 Multi-Modal Document Intelligence (RAG-Based QA System)

This project is a **Multi-Modal Retrieval-Augmented Generation (RAG)** system designed to answer questions from real-world documents that include **text + scanned images (OCR)**.  
It performs document ingestion, chunking, embedding, vector search using FAISS, and generates **context-grounded answers with page-level citations** using **Google Gemini**.

---

## ✅ Key Features

- **Multi-Modal Ingestion**
  - Extracts document text
  - Performs OCR on scanned document pages/images
- **Smart Chunking**
  - Splits extracted content into LLM-friendly chunks
- **Vector Index (FAISS)**
  - Stores embeddings for fast semantic search
- **RAG QA Chatbot**
  - Retrieves top-k relevant chunks
  - Generates grounded answers using an LLM
- **Source Attribution**
  - Provides **page-level citations** for transparency
- **Streamlit Demo UI**
  - Interactive frontend for asking questions and viewing evidence

---

## 🧠 Models & Tools Used

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database:** FAISS (stored as `index/faiss.index`)
- **LLM for Answer Generation:** Google Gemini  
  - Model: `models/gemini-flash-latest`
  - API Key: `GOOGLE_API_KEY` (stored locally in `.env`)
- **Frontend UI:** Streamlit

---

## 📂 Project Structure

IAI Task/
│── app.py # Streamlit frontend (QA interface)
│── ingest.py # Document ingestion + OCR + chunking + FAISS creation
│── query.py # CLI QA (optional)
│── rag.py # RAG logic (if used)
│── requirements.txt # Python dependencies
│── README.md # Documentation
│── index/
│ ├── faiss.index # FAISS vector index
│ ├── chunks.pkl # Stored chunks + metadata
│ ├── page_*.png # OCR extracted page images (generated)
│── venv/ # Local virtual environment (ignored in Git)
│── .env # Gemini API key (ignored in Git)


---

## ⚙️ Setup Instructions

### ✅ 1) Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
GOOGLE_API_KEY=YOUR_GEMINI_API_KEY_HERE
python ingest.py
streamlit run app.py
