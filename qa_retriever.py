from typing import Any, Dict, List, Optional, Tuple

from langchain.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
import math


def reciprocal_rank_fusion(rank_lists: List[List[int]], k: int = 60) -> List[int]:
    scores: Dict[int, float] = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: -x[1])]


class QARetriever:
    """
    Retrieval-augmented QA over FAISS with optional BM25 hybrid fusion.
    """

    def __init__(self, vector_store: FAISS, llm_runnable: Runnable, k: int = 4, hybrid: bool = False, bm25_corpus: Optional[List[Document]] = None) -> None:
        if not vector_store:
            raise ValueError("vector_store is required")
        if not llm_runnable:
            raise ValueError("llm_runnable is required")
        self.retriever = vector_store.as_retriever(search_kwargs={"k": max(k, 1)})
        self.llm = llm_runnable
        self.k = max(k, 1)
        self.hybrid = hybrid
        self.bm25 = BM25Retriever.from_documents(bm25_corpus) if (hybrid and bm25_corpus) else None

        template = (
            "You are a precise QA assistant. Use ONLY the provided context to answer.\n"
            "If the answer is not in the context, say 'I don't know'.\n\n"
            "Length: {length}\n\n"
            "Question: {question}\n\n"
            "Context:\n{context}\n\n"
            "Answer:"
        )
        self.prompt = PromptTemplate(
            input_variables=["question", "context", "length"], template=template
        )

        self.chain = {
            "context": self._context_runnable(),
            "question": RunnablePassthrough(),
            "length": (lambda _: "medium"),
        } | self.prompt | self.llm | StrOutputParser()

    def _context_runnable(self) -> Runnable:
        def _retrieve(q: str) -> str:
            if not self.hybrid or not self.bm25:
                docs = self.retriever.get_relevant_documents(q)
                return "\n\n".join(d.page_content for d in docs)
            dense_docs = self.retriever.get_relevant_documents(q)
            bm25_docs = self.bm25.get_relevant_documents(q)
            pool: List[Document] = []
            seen = set()
            for d in dense_docs + bm25_docs:
                key = (d.page_content, tuple(sorted(d.metadata.items())) if d.metadata else ())
                if key not in seen:
                    pool.append(d)
                    seen.add(key)
            dense_ranks = [pool.index(d) for d in dense_docs if d in pool]
            bm25_ranks = [pool.index(d) for d in bm25_docs if d in pool]
            fused_idx = reciprocal_rank_fusion([dense_ranks, bm25_ranks])
            fused_docs = [pool[i] for i in fused_idx[: self.k]]
            return "\n\n".join(d.page_content for d in fused_docs)

        return RunnableLambda(_retrieve)

    def set_length(self, length: str) -> None:
        self.chain = {
            "context": self._context_runnable(),
            "question": RunnablePassthrough(),
            "length": (lambda _: length),
        } | self.prompt | self.llm | StrOutputParser()

    def answer(self, question: str, length: str = "medium") -> str:
        if not question:
            return "Error: empty question"
        try:
            self.set_length(length)
            return self.chain.invoke(question)
        except Exception as e:
            return f"Error during QA: {e}"

    def retrieve(self, question: str) -> List[str]:
        ctx = self._context_runnable()
        return str(ctx.invoke(question)).split("\n\n")
