import os
from typing import List, Optional, Tuple

from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # type: ignore


def create_embeddings(_: str = "google", model_name: Optional[str] = None):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not set. Please set it in environment or .env file.")
    # Google expects the fully-qualified model id
    return GoogleGenerativeAIEmbeddings(model=model_name or "models/text-embedding-004", google_api_key=api_key)


class IngestionPipeline:
    """
    Ingest heterogeneous unstructured sources and build a FAISS vector index.

    - Sources: PDFs, text files, web URLs
    - Chunking: recursive (sliding window) or semantic chunking
    - Persistence: save/load FAISS index
    """

    def __init__(
        self,
        embeddings_backend: str = "google",
        embeddings_model_name: Optional[str] = None,
        chunking_strategy: str = "recursive",
        chunk_size: int = 800,
        chunk_overlap: int = 160,
        semantic_breakpoint_threshold: float = 0.6,
    ) -> None:
        if chunking_strategy not in {"recursive", "semantic"}:
            raise ValueError("chunking_strategy must be 'recursive' or 'semantic'")

        self.chunking_strategy = chunking_strategy
        self.embeddings = create_embeddings(embeddings_backend, embeddings_model_name)

        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", ", ", " "]
        )

        self.semantic_splitter = SemanticChunker(
            self.embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=int(semantic_breakpoint_threshold * 100),
        )

    def _load_path(self, path: str) -> List[Document]:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(path)
            return loader.load()
        loader = TextLoader(path, encoding="utf-8")
        return loader.load()

    def _load_url(self, url: str) -> List[Document]:
        loader = WebBaseLoader(url)
        return loader.load()

    def load_sources(
        self,
        file_paths: Optional[List[str]] = None,
        urls: Optional[List[str]] = None,
    ) -> List[Document]:
        file_paths = file_paths or []
        urls = urls or []
        docs: List[Document] = []
        for path in file_paths:
            docs.extend(self._load_path(path))
        for url in urls:
            docs.extend(self._load_url(url))
        return docs

    def chunk_documents(self, docs: List[Document]) -> List[Document]:
        if not docs:
            return []
        if self.chunking_strategy == "recursive":
            return self.recursive_splitter.split_documents(docs)
        chunks: List[Document] = []
        for d in docs:
            parts = self.semantic_splitter.split_text(d.page_content)
            for p in parts:
                chunks.append(Document(page_content=p, metadata=d.metadata))
        return chunks

    def build_index(self, docs: List[Document]) -> FAISS:
        if not docs:
            raise ValueError("No documents provided to index")
        return FAISS.from_documents(docs, self.embeddings)

    def persist_index(self, store: FAISS, path: str) -> None:
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        store.save_local(path)

    def load_index(self, path: str) -> FAISS:
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index not found at {path}")
        return FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)

    def ingest(
        self,
        file_paths: Optional[List[str]] = None,
        urls: Optional[List[str]] = None,
        persist_path: Optional[str] = None,
    ) -> Tuple[FAISS, int]:
        docs = self.load_sources(file_paths=file_paths, urls=urls)
        chunked = self.chunk_documents(docs)
        store = self.build_index(chunked)
        if persist_path:
            self.persist_index(store, persist_path)
        return store, len(chunked)


if __name__ == "__main__":
    pipeline = IngestionPipeline(chunking_strategy="recursive")
    try:
        vs, n = pipeline.ingest(urls=["https://en.wikipedia.org/wiki/Faiss_(software)"])
        print(f"Built index with {n} chunks")
    except Exception as e:
        print(f"Ingestion test failed: {e}")
