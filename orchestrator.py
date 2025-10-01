import os
import time
from typing import Dict, List, Optional

from ingestion import IngestionPipeline
from qa_retriever import QARetriever
from fact_checker import FactChecker
from style_reformatter import StylisticReformatter
from summarization_module import LangChainSummarizer

from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore


class Orchestrator:
    """
    Coordinates which specialized module to invoke based on user-selected mode.
    Supports optional dynamic routing using LLM analysis.
    """

    def __init__(
        self,
        index_path: Optional[str] = None,
        embeddings_backend: str = "huggingface",
        embeddings_model_name: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_temperature: float = 0.1,
        k: int = 4,
        hybrid: bool = False,
        dynamic_router: bool = False,
    ) -> None:
        self.pipeline = IngestionPipeline(
            embeddings_backend=embeddings_backend,
            embeddings_model_name=embeddings_model_name,
        )
        self.vector_store = None
        self.bm25_corpus = None
        if index_path:
            try:
                self.vector_store = self.pipeline.load_index(index_path)
            except Exception:
                self.vector_store = None

        self.llm = self._init_llm(llm_model or os.getenv("LLM_MODEL", "gemini-2.5-flash"), llm_temperature)

        self.summarizer = LangChainSummarizer(self.llm)
        self.fact_checker = FactChecker(self.llm)
        self.styler = StylisticReformatter(self.llm)

        self.qa = None
        self.k = k
        self.hybrid = hybrid
        self.dynamic_router = dynamic_router
        if self.vector_store is not None:
            try:
                docs = self.vector_store.docstore._dict.values()  # type: ignore[attr-defined]
                self.bm25_corpus = list(docs)
            except Exception:
                self.bm25_corpus = None
            self.qa = QARetriever(self.vector_store, self.llm, k=self.k, hybrid=self.hybrid, bm25_corpus=self.bm25_corpus)

    def _init_llm(self, model: str, temperature: float):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set. Please set it in environment or .env file.")
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, api_key=api_key)

    def ingest(self, file_paths: Optional[List[str]] = None, urls: Optional[List[str]] = None, persist_path: Optional[str] = None) -> int:
        store, n_chunks = self.pipeline.ingest(file_paths=file_paths, urls=urls, persist_path=persist_path)
        self.vector_store = store
        try:
            docs = self.vector_store.docstore._dict.values()  # type: ignore[attr-defined]
            self.bm25_corpus = list(docs)
        except Exception:
            self.bm25_corpus = None
        self.qa = QARetriever(self.vector_store, self.llm, k=self.k, hybrid=self.hybrid, bm25_corpus=self.bm25_corpus)
        return n_chunks

    def _route(self, query: str, requested_mode: Optional[str]) -> str:
        if not self.dynamic_router:
            return requested_mode or "qa"
        sys_prompt = (
            "Classify the user request into one of: summarize, qa, verify, paraphrase. "
            "Return only the label."
        )
        try:
            out = self.llm.invoke([{"role": "system", "content": sys_prompt}, {"role": "user", "content": query}])
            label = getattr(out, "content", str(out)).strip().lower()
            if label in {"summarize", "qa", "verify", "paraphrase"}:
                return label
        except Exception:
            pass
        return requested_mode or "qa"

    def run(self, mode: Optional[str], query: str, style: Optional[str] = None, length: str = "medium") -> Dict[str, str]:
        route = self._route(query, mode.lower() if mode else None)
        start = time.time()
        used_modules: List[str] = []

        if route == "summarize":
            used_modules.append("summarizer")
            output = self.summarizer.summarize(query, length=length)
            latency = time.time() - start
            return {"mode": route, "modules": ",".join(used_modules), "latency_sec": f"{latency:.3f}", "output": output}

        if route == "qa":
            if not self.qa:
                return {"mode": route, "error": "Vector store not initialized. Ingest data first."}
            used_modules.append("retriever")
            output = self.qa.answer(query, length=length)
            latency = time.time() - start
            return {"mode": route, "modules": ",".join(used_modules), "latency_sec": f"{latency:.3f}", "output": output}

        if route == "verify":
            if not self.qa:
                return {"mode": route, "error": "Vector store not initialized. Ingest data first."}
            used_modules.extend(["retriever", "fact_checker"])
            ctx_docs = self.qa.retrieve(query)
            answer = self.qa.answer(query, length=length)
            verification = self.fact_checker.verify(query, answer, ctx_docs)
            latency = time.time() - start
            return {
                "mode": route,
                "modules": ",".join(used_modules),
                "latency_sec": f"{latency:.3f}",
                "answer": answer,
                "verification": verification,
            }

        if route == "paraphrase":
            used_modules.append("styler")
            out = self.styler.reformat(query, style or "formal")
            latency = time.time() - start
            return {"mode": route, "modules": ",".join(used_modules), "latency_sec": f"{latency:.3f}", "output": out}

        return {"mode": route, "error": "Unknown mode"}
