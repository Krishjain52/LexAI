"""
rag_engine.py — Legal RAG Q&A
Zero langchain. Only: groq, pypdf, sentence-transformers, numpy, python-dotenv
"""

import os
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pypdf
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────
VECTOR_STORE_DIR = Path("data/vectorstore")
CHUNK_SIZE       = 800
CHUNK_OVERLAP    = 100
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
GROQ_MODEL       = "llama-3.3-70b-versatile"

LEGAL_PROMPT = """\
You are an expert legal assistant. Use ONLY the context below to answer.
If the answer is not in the context, say:
"I couldn't find a definitive answer in the provided documents. Please consult a qualified legal professional."

Rules:
- Cite relevant clauses or sections when possible
- Use precise legal terminology
- Flag when professional legal advice is needed

Context:
{context}

Question: {question}

Answer:"""


# ── Text Splitting ─────────────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Simple recursive character splitter — no langchain needed."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        # Try to split on paragraph, then newline, then space
        if end < len(text):
            for sep in ["\n\n", "\n", ". ", " "]:
                idx = text.rfind(sep, start, end)
                if idx > start:
                    end = idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks


# ── Document Loading ───────────────────────────────────────────────────────────

class Chunk:
    def __init__(self, text: str, source: str, page: int):
        self.text   = text
        self.source = source
        self.page   = page


def _load_pdf(path: str) -> List[Chunk]:
    chunks = []
    with open(path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                for chunk in _split_text(text):
                    chunks.append(Chunk(chunk, Path(path).name, i + 1))
    return chunks


def _load_text(path: str) -> List[Chunk]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return [Chunk(c, Path(path).name, 1) for c in _split_text(text)]


# ── Vector Store (pure numpy cosine) ──────────────────────────────────────────

class VectorStore:
    def __init__(self):
        self.chunks:  List[Chunk]          = []
        self.matrix:  Optional[np.ndarray] = None   # shape (N, dim), L2-normalised

    def add(self, chunks: List[Chunk], embedder: SentenceTransformer):
        texts   = [c.text for c in chunks]
        vecs    = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        self.matrix = np.vstack([self.matrix, vecs]) if self.matrix is not None else vecs
        self.chunks.extend(chunks)

    def search(self, query: str, embedder: SentenceTransformer, k: int = 5) -> List[Tuple[Chunk, float]]:
        q = embedder.encode(query, normalize_embeddings=True)
        scores = self.matrix @ q          # cosine similarity (vectors are normalised)
        top_k  = int(min(k, len(self.chunks)))
        idx    = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in idx]

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        np.save(str(directory / "matrix.npy"), self.matrix)
        with open(directory / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        vs = cls()
        vs.matrix = np.load(str(directory / "matrix.npy"))
        with open(directory / "chunks.pkl", "rb") as f:
            vs.chunks = pickle.load(f)
        return vs

    @property
    def ready(self) -> bool:
        return self.matrix is not None and len(self.chunks) > 0


# ── Main Engine ────────────────────────────────────────────────────────────────

class LegalRAGEngine:
    def __init__(self):
        self.embedder     = SentenceTransformer(EMBEDDING_MODEL)
        self.store        = VectorStore()
        self.indexed_files: List[str] = []
        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
        self._try_load()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _try_load(self):
        """Silently load persisted store on startup."""
        try:
            if (VECTOR_STORE_DIR / "matrix.npy").exists():
                self.store = VectorStore.load(VECTOR_STORE_DIR)
                meta = VECTOR_STORE_DIR / "meta.pkl"
                if meta.exists():
                    with open(meta, "rb") as f:
                        self.indexed_files = pickle.load(f)
        except Exception as e:
            print(f"[WARN] Could not load existing store: {e}")

    def _save(self):
        self.store.save(VECTOR_STORE_DIR)
        with open(VECTOR_STORE_DIR / "meta.pkl", "wb") as f:
            pickle.dump(self.indexed_files, f)

    # ── Public API ─────────────────────────────────────────────────────────────

    def index_files(self, file_paths: List[str]) -> int:
        """Parse, chunk, embed and persist documents. Returns chunk count."""
        all_chunks: List[Chunk] = []
        for path in file_paths:
            ext = Path(path).suffix.lower()
            try:
                if ext == ".pdf":
                    all_chunks.extend(_load_pdf(path))
                elif ext in (".txt", ".md"):
                    all_chunks.extend(_load_text(path))
            except Exception as e:
                print(f"[WARN] {path}: {e}")

        if not all_chunks:
            raise ValueError("No content could be extracted from the uploaded files.")

        self.store = VectorStore()
        self.store.add(all_chunks, self.embedder)
        self.indexed_files = [Path(p).name for p in file_paths]
        self._save()
        return len(all_chunks)

    def has_index(self) -> bool:
        return self.store.ready

    def query(self, question: str) -> Tuple[str, List[dict]]:
        if not self.has_index():
            raise RuntimeError("No documents indexed yet.")

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY is not set.")

        results = self.store.search(question, self.embedder, k=5)
        context = "\n\n---\n\n".join(r.text for r, _ in results)

        client   = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "You are a professional legal assistant."},
                {"role": "user",   "content": LEGAL_PROMPT.format(context=context, question=question)},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        answer = response.choices[0].message.content

        sources = [
            {
                "file":    r.source,
                "page":    r.page,
                "snippet": r.text[:400],
                "score":   round(score, 4),
            }
            for r, score in results
        ]
        return answer, sources

    def similarity_search(self, query: str, k: int = 4) -> List[dict]:
        if not self.has_index():
            return []
        return [
            {
                "file":    r.source,
                "page":    r.page,
                "snippet": r.text[:300],
                "score":   round(score, 4),
            }
            for r, score in self.store.search(query, self.embedder, k=k)
        ]
