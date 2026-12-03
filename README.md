# rag-pipeline

A Retrieval-Augmented Generation (RAG) system in Python. Put documents in `data/` (or upload them), ask a question, and get an answer grounded in those documents, with citations to the file and page it came from.

## Features

- **Multi-format ingestion** – PDF, Word, Excel, CSV, TXT and Markdown, each chunk tagged with its source file and page
- **Incremental indexing** – a SHA-256 manifest means only new or changed files are re-embedded; deleted files are dropped from the index
- **Hybrid retrieval** – FAISS vector search (cosine similarity) and BM25 keyword search, merged with reciprocal rank fusion
- **Re-ranking** – a cross-encoder re-scores the candidates against the question before they reach the LLM
- **Grounded, cited answers** – the LLM answers only from the retrieved passages and cites them like `[1]`; questions with no relevant passage get "I couldn't find an answer" instead of a guess
- **FastAPI service + Streamlit chat UI** – ask questions, upload documents and re-index over HTTP

## How it works

```mermaid
flowchart LR
    A[data/ files] --> B[Load + tag source/page]
    B --> C[Chunk]
    C --> D[Embed<br/>all-MiniLM-L6-v2]
    D --> E[(FAISS index)]
    C --> F[(BM25 index)]
    Q[Question] --> E & F
    E & F --> G[Reciprocal rank fusion]
    G --> H[Cross-encoder re-rank]
    H --> I{Relevant?}
    I -- yes --> J[Groq LLM<br/>answer + citations]
    I -- no --> K["I couldn't find an answer"]
```

| Step | Code |
|---|---|
| Load files, tag source and page | `src/data_loader.py` |
| Chunk and embed | `src/embedding.py` |
| FAISS index with per-file add/remove | `src/vectorstore.py` |
| Incremental sync with the data folder | `src/indexer.py` |
| Hybrid search + re-ranking | `src/retriever.py` |
| Grounded answer with citations | `src/search.py` |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

You can get a free key at https://console.groq.com/keys.

## Usage

**Command line**

```bash
python app.py "What are the types of machine learning?"
```

```
Answer:
The types of machine learning are: 1. Supervised Learning 2. Unsupervised Learning 3. Reinforcement Learning [1]

Sources:
  [1] text_files/machine_learning.txt  (relevance 9.273)
```

**API**

```bash
uvicorn api:app --port 8000
```

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Status and number of indexed chunks |
| POST | `/ask` | `{"question": "...", "top_k": 3}` → answer + sources |
| POST | `/documents` | Upload a file (multipart) and index it |
| POST | `/ingest` | Re-scan `data/` for new, changed or deleted files |

Interactive docs at http://localhost:8000/docs.

**Chat UI** (with the API running)

```bash
streamlit run ui.py
```

**Tests**

```bash
pytest
```

## Project structure

```
├── app.py                  # command-line entry point
├── api.py                  # FastAPI service
├── ui.py                   # Streamlit chat UI
├── src/
│   ├── data_loader.py      # multi-format loading with source/page metadata
│   ├── embedding.py        # chunking + embeddings
│   ├── vectorstore.py      # FAISS index (cosine similarity, add/remove per file)
│   ├── indexer.py          # incremental indexing
│   ├── retriever.py        # hybrid search + cross-encoder re-ranking
│   └── search.py           # grounded answers with citations
├── tests/                  # unit tests
├── notebook/               # document & PDF loader experiments
├── agenticrag/             # agentic RAG with LangGraph
├── 1-rag_evaluation.ipynb  # evaluating RAG answers
└── data/                   # your documents
```

## License

GPL-3.0, see [LICENSE](LICENSE).
