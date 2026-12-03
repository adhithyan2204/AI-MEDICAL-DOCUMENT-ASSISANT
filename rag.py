"""PDF extraction, chunking, multilingual embeddings and FAISS retrieval."""
import re
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL = None
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL

def clean(text):
    text = (text or "").replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_pages(pdf_bytes):
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    try:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")
            if len(text.strip()) < 30:
                try:
                    import pytesseract
                    from PIL import Image
                    pixmap = page.get_pixmap(dpi=200, alpha=False)
                    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    text = pytesseract.image_to_string(image)
                except Exception:
                    pass
            cleaned = clean(text)
            if cleaned:
                pages.append((page_number, cleaned))
    finally:
        document.close()
    return pages

def chunk_pages(pages, size=650, overlap_lines=1):
    chunks = []
    for page_number, page_text in pages:
        lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        buffer = []
        current_len = 0
        for line in lines:
            if buffer and current_len + len(line) + 1 > size:
                chunks.append({"page": page_number, "text": "\n".join(buffer)})
                buffer = buffer[-overlap_lines:] if overlap_lines else []
                current_len = sum(len(item) + 1 for item in buffer)
            buffer.append(line)
            current_len += len(line) + 1
        if buffer:
            chunks.append({"page": page_number, "text": "\n".join(buffer)})
    return chunks

class VectorStore:
    def __init__(self, chunks):
        if not chunks:
            raise ValueError("No text chunks are available to index.")
        self.chunks = chunks
        embeddings = get_model().encode(
            [chunk["text"] for chunk in chunks],
            normalize_embeddings=True, show_progress_bar=False
        )
        embeddings = np.asarray(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self, query, k=5):
        if not self.chunks:
            return []
        query_vector = get_model().encode([query], normalize_embeddings=True)
        scores, indexes = self.index.search(
            np.asarray(query_vector, dtype="float32"), min(k, len(self.chunks))
        )
        return [
            dict(self.chunks[index], score=float(score))
            for score, index in zip(scores[0], indexes[0]) if index >= 0
        ]
