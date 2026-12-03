# rag-pipeline

A Retrieval-Augmented Generation (RAG) pipeline in Python. Drop your documents into `data/`, ask a question, and get an answer grounded in those documents.

## How it works

1. **Load** – read PDF, TXT, CSV, Excel, Word and JSON files into LangChain `Document` objects (`src/data_loader.py`)
2. **Chunk** – split documents into overlapping chunks with `RecursiveCharacterTextSplitter` (`src/embedding.py`)
3. **Embed** – turn each chunk into a vector with `all-MiniLM-L6-v2` from sentence-transformers (`src/embedding.py`)
4. **Store** – index the vectors in FAISS and save the index to `faiss_store/` (`src/vectorstore.py`)
5. **Retrieve** – find the top-k chunks closest to the question (`src/vectorstore.py`)
6. **Generate** – send the retrieved context to a Groq-hosted LLM to write the answer (`src/search.py`)

The index is built on the first run and reused after that.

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

Put your files in `data/`, then run:

```bash
python app.py "What are the types of machine learning?"
```

To rebuild the index after adding new files, delete the `faiss_store/` folder and run again.

## Project structure

```
├── app.py                  # entry point
├── src/
│   ├── data_loader.py      # multi-format document loading
│   ├── embedding.py        # chunking + embeddings
│   ├── vectorstore.py      # FAISS index build/save/load/query
│   └── search.py           # retrieval + LLM answer
├── notebook/               # document & PDF loader experiments
├── agenticrag/             # agentic RAG with LangGraph
├── 1-rag_evaluation.ipynb  # evaluating RAG answers
└── data/                   # your documents
```

## Credits

Based on Krish Naik's [RAG-Tutorials](https://github.com/krishnaik06/RAG-Tutorials), licensed under GPL-3.0.
