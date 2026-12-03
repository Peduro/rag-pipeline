from pathlib import Path
from typing import Callable, Dict, List

from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document


def _load_excel(path: Path) -> List[Document]:
    """One document per sheet, rows written out as CSV text so the values stay readable."""
    import pandas as pd

    docs = []
    for sheet, frame in pd.read_excel(path, sheet_name=None).items():
        if not frame.empty:
            docs.append(Document(page_content=frame.to_csv(index=False), metadata={"sheet": sheet}))
    return docs


LOADERS: Dict[str, Callable[[Path], List[Document]]] = {
    ".pdf": lambda p: PyPDFLoader(str(p)).load(),
    ".txt": lambda p: TextLoader(str(p), autodetect_encoding=True).load(),
    ".md": lambda p: TextLoader(str(p), autodetect_encoding=True).load(),
    ".csv": lambda p: CSVLoader(str(p), autodetect_encoding=True).load(),
    ".docx": lambda p: Docx2txtLoader(str(p)).load(),
    ".xlsx": _load_excel,
}
SUPPORTED_EXTENSIONS = set(LOADERS)


def list_files(data_dir: str | Path) -> List[Path]:
    """All supported files under data_dir, in a stable order."""
    root = Path(data_dir)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def load_file(path: Path, data_dir: str | Path) -> List[Document]:
    """Load one file and tag every document with its source path (relative to data_dir) and page number."""
    docs = LOADERS[path.suffix.lower()](path)
    source = path.resolve().relative_to(Path(data_dir).resolve()).as_posix()
    for doc in docs:
        page = doc.metadata.get("page")
        metadata = {"source": source, "page": page + 1 if isinstance(page, int) else None}
        if "sheet" in doc.metadata:
            metadata["sheet"] = doc.metadata["sheet"]
        doc.metadata = metadata
    return docs


def load_all_documents(data_dir: str | Path = "data") -> List[Document]:
    """Load every supported file in data_dir. Files that fail to load are reported and skipped."""
    documents = []
    for path in list_files(data_dir):
        try:
            documents.extend(load_file(path, data_dir))
        except Exception as e:
            print(f"[ERROR] Failed to load {path}: {e}")
    print(f"[INFO] Loaded {len(documents)} documents from {data_dir}")
    return documents


if __name__ == "__main__":
    docs = load_all_documents("data")
    print("Example document:", docs[0] if docs else None)
