import json
import os
from typing import Dict, List, Tuple

import faiss
import numpy as np


class FaissVectorStore:
    """Cosine-similarity FAISS index that keeps each chunk's text and source.

    Chunks get stable integer ids, so all chunks of one file can be removed when that file
    changes or is deleted, without rebuilding the whole index.
    """

    def __init__(self, persist_dir: str, dim: int):
        self.persist_dir = persist_dir
        self.dim = dim
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.chunks: Dict[int, dict] = {}
        self.next_id = 0

    @property
    def index_path(self) -> str:
        return os.path.join(self.persist_dir, "faiss.index")

    @property
    def chunks_path(self) -> str:
        return os.path.join(self.persist_dir, "chunks.json")

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, embeddings: np.ndarray, chunks: List[dict]) -> List[int]:
        ids = list(range(self.next_id, self.next_id + len(chunks)))
        self.next_id += len(chunks)
        self.index.add_with_ids(np.ascontiguousarray(embeddings, dtype="float32"), np.array(ids, dtype="int64"))
        self.chunks.update(zip(ids, chunks))
        return ids

    def remove_source(self, source: str) -> int:
        ids = [i for i, chunk in self.chunks.items() if chunk["source"] == source]
        if ids:
            self.index.remove_ids(np.array(ids, dtype="int64"))
            for i in ids:
                del self.chunks[i]
        return len(ids)

    def search(self, query_embedding: np.ndarray, k: int) -> List[Tuple[int, float]]:
        if self.index.ntotal == 0:
            return []
        scores, ids = self.index.search(query_embedding.reshape(1, -1).astype("float32"), min(k, self.index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def save(self) -> None:
        os.makedirs(self.persist_dir, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump({"next_id": self.next_id, "chunks": self.chunks}, f)

    def load(self) -> bool:
        """Load a saved index. Returns False if there is nothing saved yet."""
        if not (os.path.exists(self.index_path) and os.path.exists(self.chunks_path)):
            return False
        self.index = faiss.read_index(self.index_path)
        with open(self.chunks_path, encoding="utf-8") as f:
            data = json.load(f)
        self.next_id = data["next_id"]
        self.chunks = {int(i): chunk for i, chunk in data["chunks"].items()}
        print(f"[INFO] Loaded FAISS index with {len(self.chunks)} chunks from {self.persist_dir}")
        return True
