import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

class PdfIngestion:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest(self, pdf_path: str, vector_store) -> int:
        """
        Loads a PDF, splits it into chunks and adds to the vector store.
        Returns the number of chunks added.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF missing at: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, 
            chunk_overlap=self.chunk_overlap
        )
        all_splits = text_splitter.split_documents(docs)

        # Adiciona chunks ao vector store
        vector_store.add_documents(documents=all_splits)
        return len(all_splits)
