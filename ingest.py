import os
import pickle

import faiss
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from sentence_transformers import SentenceTransformer

# ✅ Set Tesseract path (ONLY if needed)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

PDF_PATH = "data/qatar_test_doc.pdf"
INDEX_DIR = "index"

os.makedirs(INDEX_DIR, exist_ok=True)

MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def split_into_chunks(text, chunk_size=800):
    words = text.split()
    chunks = []
    current = []

    for word in words:
        current.append(word)
        if len(" ".join(current)) >= chunk_size:
            chunks.append(" ".join(current))
            current = []

    if current:
        chunks.append(" ".join(current))

    return chunks


def extract_text_and_ocr(pdf_path):
    doc = fitz.open(pdf_path)
    all_chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # ✅ Extract normal text
        text = page.get_text("text").strip()

        # ✅ OCR text from images
        images = page.get_images(full=True)
        ocr_texts = []

        for img_index, img in enumerate(images):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)

            if pix.n > 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)

            img_path = f"{INDEX_DIR}/page_{page_num+1}_img_{img_index}.png"
            pix.save(img_path)

            img_pil = Image.open(img_path)
            ocr_text = pytesseract.image_to_string(img_pil).strip()

            if ocr_text:
                ocr_texts.append(ocr_text)

        full_text = f"PAGE {page_num+1}\n{text}\n\nOCR_TEXT:\n{' '.join(ocr_texts)}".strip()

        chunks = split_into_chunks(full_text)
        for c in chunks:
            all_chunks.append({"page": page_num + 1, "text": c})

    return all_chunks


def build_faiss_index(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = MODEL.encode(texts, show_progress_bar=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, f"{INDEX_DIR}/faiss.index")

    with open(f"{INDEX_DIR}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("✅ FAISS index created and saved!")


if __name__ == "__main__":
    print("✅ Reading PDF and extracting text + OCR...")
    chunks = extract_text_and_ocr(PDF_PATH)

    print(f"✅ Total chunks created: {len(chunks)}")
    print("✅ Building FAISS index...")
    build_faiss_index(chunks)

    print("✅ Ingestion Completed Successfully!")
