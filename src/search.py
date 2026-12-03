import os
import threading
from typing import Dict, List

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.embedding import EmbeddingPipeline
from src.indexer import Indexer
from src.retriever import HybridRetriever
from src.vectorstore import FaissVectorStore

load_dotenv()

NOT_FOUND = "I couldn't find an answer to that in the documents."

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite the passages you use inline, like [1] or [2]. "
    f"If the passages do not contain the answer, reply exactly: {NOT_FOUND}"
)


def source_label(chunk: dict) -> str:
    label = chunk["source"]
    if chunk.get("page"):
        label += f", page {chunk['page']}"
    if chunk.get("sheet"):
        label += f", sheet {chunk['sheet']}"
    return label


class RAGSearch:
    """End-to-end RAG: keeps the index in sync with the data folder, retrieves the best chunks
    and asks the LLM for an answer that cites them."""

    def __init__(self, data_dir: str = "data", persist_dir: str = "faiss_store",
                 llm_model: str = "openai/gpt-oss-20b", min_relevance: float = -5.0):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to a .env file in the project root.")
        self.min_relevance = min_relevance
        self._lock = threading.Lock()

        self.embedder = EmbeddingPipeline()
        self.store = FaissVectorStore(persist_dir, self.embedder.dim)
        self.store.load()
        self.indexer = Indexer(data_dir, self.store, self.embedder)
        self.indexer.sync()
        self.retriever = HybridRetriever(self.store, self.embedder)
        self.llm = ChatGroq(api_key=api_key, model=llm_model, temperature=0)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def sync(self) -> Dict[str, List[str]]:
        """Pick up new, changed or deleted files in the data folder."""
        with self._lock:
            changes = self.indexer.sync()
            self.retriever.refresh()
        return changes

    def ask(self, question: str, top_k: int = 3) -> dict:
        with self._lock:
            hits = self.retriever.retrieve(question, top_k=top_k)
        hits = [h for h in hits if h["score"] >= self.min_relevance]
        if not hits:
            return {"answer": NOT_FOUND, "sources": []}

        context = "\n\n".join(f"[{n}] ({source_label(h)})\n{h['text']}" for n, h in enumerate(hits, start=1))
        response = self.llm.invoke([
            ("system", SYSTEM_PROMPT),
            ("human", f"Context:\n{context}\n\nQuestion: {question}"),
        ])
        sources = [{"ref": n, "source": h["source"], "page": h.get("page"), "sheet": h.get("sheet"),
                    "score": round(h["score"], 3), "text": h["text"]} for n, h in enumerate(hits, start=1)]
        return {"answer": response.content, "sources": sources}
