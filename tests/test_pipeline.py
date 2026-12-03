import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest
from langchain_core.documents import Document

from src.data_loader import load_all_documents
from src.indexer import Indexer
from src.retriever import reciprocal_rank_fusion, tokenize
from src.vectorstore import FaissVectorStore

DIM = 8


class FakeEmbedder:
    """Deterministic stand-in for the sentence-transformers model, so tests don't download anything."""

    dim = DIM

    def chunk_documents(self, documents):
        return [Document(page_content=d.page_content, metadata=d.metadata) for d in documents]

    def embed(self, texts):
        vectors = []
        for text in texts:
            seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).standard_normal(DIM)
            vectors.append(v / np.linalg.norm(v))
        return np.array(vectors, dtype="float32")


@pytest.fixture
def workspace(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    store = FaissVectorStore(str(tmp_path / "store"), DIM)
    return data, store, Indexer(str(data), store, FakeEmbedder())


def test_rrf_ranks_items_found_by_both_retrievers_first():
    fused = [i for i, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]])]
    assert fused[:2] == [1, 3]
    assert set(fused) == {1, 2, 3, 4}


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("What's FAISS, really?") == ["what", "s", "faiss", "really"]


def test_store_save_load_and_remove(tmp_path):
    store = FaissVectorStore(str(tmp_path), DIM)
    vectors = FakeEmbedder().embed(["a", "b", "c"])
    store.add(vectors, [{"text": t, "source": s} for t, s in [("a", "x.txt"), ("b", "x.txt"), ("c", "y.txt")]])
    store.save()

    loaded = FaissVectorStore(str(tmp_path), DIM)
    assert loaded.load()
    assert loaded.search(vectors[2], 1)[0][0] == 2
    assert loaded.remove_source("x.txt") == 2
    assert [chunk["text"] for chunk in loaded.chunks.values()] == ["c"]
    assert loaded.index.ntotal == 1


def test_incremental_sync_only_reindexes_what_changed(workspace):
    data, store, indexer = workspace
    (data / "a.txt").write_text("alpha facts")
    (data / "b.txt").write_text("beta facts")
    assert sorted(indexer.sync()["added"]) == ["a.txt", "b.txt"]

    assert not any(indexer.sync().values())  # nothing changed, nothing re-embedded

    (data / "a.txt").write_text("alpha facts, revised")
    (data / "b.txt").unlink()
    (data / "c.txt").write_text("gamma facts")
    changes = indexer.sync()
    assert (changes["added"], changes["updated"], changes["removed"]) == (["c.txt"], ["a.txt"], ["b.txt"])
    assert sorted(c["text"] for c in store.chunks.values()) == ["alpha facts, revised", "gamma facts"]


def test_manifest_survives_restart(workspace):
    data, store, indexer = workspace
    (data / "a.txt").write_text("alpha facts")
    indexer.sync()

    reloaded = FaissVectorStore(store.persist_dir, DIM)
    reloaded.load()
    assert not any(Indexer(str(data), reloaded, FakeEmbedder()).sync().values())


def write_docx(path, text):
    xml = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
           f'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"/>')
        z.writestr("word/document.xml", xml)


def test_loads_word_excel_and_csv_with_sources(tmp_path):
    write_docx(tmp_path / "notes.docx", "Quarterly revenue grew 12 percent")
    pd.DataFrame({"city": ["Chennai"], "sales": [120]}).to_excel(tmp_path / "sales.xlsx", sheet_name="Q1",
                                                                  index=False)
    (tmp_path / "people.csv").write_text("name,role\nAsha,engineer\n")

    docs = {d.metadata["source"]: d for d in load_all_documents(tmp_path)}
    assert "Quarterly revenue grew 12 percent" in docs["notes.docx"].page_content
    assert "Chennai" in docs["sales.xlsx"].page_content and docs["sales.xlsx"].metadata["sheet"] == "Q1"
    assert "Asha" in docs["people.csv"].page_content
