# LexAI — Legal Document Q&A

A local RAG (Retrieval-Augmented Generation) system for querying legal documents using natural language. Upload contracts, NDAs, legislation, or any legal text — then ask questions and get precise, cited answers powered by Groq's LLaMA 3.3 70B.

---

## What it does

- **Upload** PDF, TXT, or Markdown legal documents via the sidebar
- **Index** documents into a local vector store (no external database needed)
- **Ask** questions in plain English and get professional legal answers
- **Search** for semantically similar passages across your documents

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Groq API — LLaMA 3.3 70B |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector search | NumPy cosine similarity |
| PDF parsing | pypdf |

No LangChain. No external vector database. Minimal dependencies, works entirely on your machine.

---

## Project Structure

```
legal-rag/
├── app.py                  # Streamlit frontend
├── requirements.txt        # Dependencies
├── .env.example            # Environment variable template
├── .gitignore
├── data/
│   ├── vectorstore/        # Auto-created on first index
│   └── sample_nda.txt      # Sample document to test with
└── utils/
    ├── __init__.py
    └── rag_engine.py       # RAG pipeline (load, chunk, embed, query)
```

---

## Setup

### 1. Get a Groq API Key

Sign up for free at [console.groq.com](https://console.groq.com) and create an API key.

### 2. Clone and install

```bash
git clone <your-repo-url>
cd legal-rag

python -m venv venv
source venv/bin/activate       

pip install -r requirements.txt
```

### 3. Configure your API key

```bash
cp .env.example .env
```

Open `.env` and add your key:

```
GROQ_API_KEY=gsk_your_key_here
```

### 4. Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Usage

1. **Upload documents** — use the sidebar to upload one or more PDF/TXT files
2. **Index** — click "Index Documents" and wait for embedding to complete
3. **Ask questions** — type your question in the input box at the top and hit "Submit Query"
4. **Similarity Search** — use the second button to find raw matching passages without LLM generation

The vector store is saved to `data/vectorstore/` automatically, so your indexed documents persist across app restarts.

---

## Example Questions

Once you've uploaded a contract or legal document, try:

- *What are the termination clauses?*
- *What are the indemnification obligations of each party?*
- *Is there a non-compete clause, and what does it cover?*
- *What happens to confidential information after the agreement ends?*
- *What jurisdiction governs this agreement?*

---

## How it works

```
Upload PDF/TXT
      │
      ▼
Extract text (pypdf / plain read)
      │
      ▼
Split into overlapping chunks (800 tokens, 100 overlap)
      │
      ▼
Embed with all-MiniLM-L6-v2 → NumPy matrix saved to disk
      │
      ▼
On query → embed question → cosine similarity → top 5 chunks
      │
      ▼
Chunks + question → Groq LLaMA 3.3 70B → answer
```

---

## Notes

- The vector index is rebuilt each time you click "Index Documents". To add new documents to an existing index, upload all files together.
- The app works fully offline except for LLM inference (Groq API call).
- For large documents (100+ pages), indexing may take 30–60 seconds on first run while the embedding model downloads.

---

## Disclaimer

LexAI is a research and productivity tool. It does **not** constitute legal advice. Always consult a qualified legal professional for matters requiring legal judgment.
