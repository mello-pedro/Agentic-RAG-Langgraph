import argparse
import sys

from configs.config import vector_store
from ingestion.ingestion import PdfIngestion
from graph.graph import build_graph

def main():
    parser = argparse.ArgumentParser(
        description="Agentic LangGraph RAG — ingest documents and query with an LLM agent",
    )
    parser.add_argument(
        "--ingest",
        type=str,
        default=None,
        help="Path to a PDF file to ingest into the vector store",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Question to ask the agent",
    )
    args = parser.parse_args()

    # 1. Ingest (optional)
    if args.ingest:
        print(f"Ingesting PDF: {args.ingest}")
        ingestion = PdfIngestion()
        n_chunks = ingestion.ingest(args.ingest, vector_store)
        print(f"{n_chunks} chunks added to the vector store.\n")

    # 2. Query
    if args.query is None:
        if args.ingest:
            print("Ingestion complete. Execute with --query to interact.")
            sys.exit(0)
        else:
            parser.print_help()
            sys.exit(1)

    graph = build_graph()
    
    print(f"Query: {args.query}\n")
    try:
        results = graph.invoke({"messages": args.query})
        print(results["messages"][-1].content)
    except Exception as e:
         print(f"Error invoking graph: {e}")

if __name__ == "__main__":
    main()
