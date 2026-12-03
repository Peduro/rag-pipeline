import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List

from src.data_loader import list_files, load_file
from src.vectorstore import FaissVectorStore


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Indexer:
    """Keeps the vector store in sync with the data folder.

    A manifest stores a SHA-256 hash per file. On each sync only new or changed files are
    loaded, chunked and embedded; chunks of changed or deleted files are removed first.
    """

    def __init__(self, data_dir: str, store: FaissVectorStore, embedder):
        self.data_dir = data_dir
        self.store = store
        self.embedder = embedder
        self.manifest_path = os.path.join(store.persist_dir, "manifest.json")
        self.manifest: Dict[str, str] = {}
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, encoding="utf-8") as f:
                self.manifest = json.load(f)

    def sync(self) -> Dict[str, List[str]]:
        root = Path(self.data_dir).resolve()
        current = {p.resolve().relative_to(root).as_posix(): p for p in list_files(self.data_dir)}
        hashes = {source: file_hash(path) for source, path in current.items()}

        changes = {"added": [], "updated": [], "removed": [], "failed": []}
        for source in sorted(set(self.manifest) - set(current)):
            self.store.remove_source(source)
            del self.manifest[source]
            changes["removed"].append(source)

        for source, path in current.items():
            if self.manifest.get(source) == hashes[source]:
                continue
            status = "updated" if source in self.manifest else "added"
            self.store.remove_source(source)
            try:
                chunks = self.embedder.chunk_documents(load_file(path, self.data_dir))
            except Exception as e:
                print(f"[ERROR] Failed to load {source}: {e}")
                self.manifest.pop(source, None)
                changes["failed"].append(source)
                continue
            if chunks:
                embeddings = self.embedder.embed([c.page_content for c in chunks])
                self.store.add(embeddings, [{"text": c.page_content, **c.metadata} for c in chunks])
            self.manifest[source] = hashes[source]
            changes[status].append(source)

        if any(changes.values()):
            self.store.save()
            with open(self.manifest_path, "w", encoding="utf-8") as f:
                json.dump(self.manifest, f, indent=2)
        print(f"[INFO] Index sync: {', '.join(f'{len(v)} {k}' for k, v in changes.items())}; "
              f"{len(self.store)} chunks in index")
        return changes
