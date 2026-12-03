import argparse

from src.search import RAGSearch, source_label

DEFAULT_QUERY = "What are the types of machine learning?"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a question about the documents in ./data")
    parser.add_argument("question", nargs="*", help="the question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="number of chunks to use as context")
    args = parser.parse_args()
    question = " ".join(args.question) or DEFAULT_QUERY

    # Indexes new or changed files in ./data, then answers from the index
    rag = RAGSearch()
    result = rag.ask(question, top_k=args.top_k)

    print(f"\nQuestion: {question}\n\nAnswer:\n{result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  [{s['ref']}] {source_label(s)}  (relevance {s['score']})")
