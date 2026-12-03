from typing import List

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


class EmbeddingPipeline:
    """Splits documents into overlapping chunks and turns text into normalized embedding vectors."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.model = SentenceTransformer(model_name)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        print(f"[INFO] Loaded embedding model: {model_name}")

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        return self.splitter.split_documents(documents)

    def embed(self, texts: List[str]) -> np.ndarray:
        # Normalized vectors, so an inner-product index ranks by cosine similarity.
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
