import sys
from src.search import RAGSearch

DEFAULT_QUERY = "What are the types of machine learning?"

if __name__ == "__main__":
    # Usage: python app.py "your question here"
    query = " ".join(sys.argv[1:]) or DEFAULT_QUERY

    # Builds the FAISS index from ./data on the first run, then reuses it
    rag_search = RAGSearch()

    print(f"\nQuestion: {query}")
    answer = rag_search.search_and_summarize(query, top_k=3)
    print(f"\nAnswer:\n{answer}")
