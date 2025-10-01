from langchain.prompts import PromptTemplate
from langchain_core.runnables import Runnable


class FactChecker:
    """
    Uses an LLM to verify an answer against provided context snippets and produce a verdict.
    """

    def __init__(self, llm_runnable: Runnable) -> None:
        if not llm_runnable:
            raise ValueError("llm_runnable is required")
        self.llm = llm_runnable
        template = (
            "You are a strict fact-checker. Compare the ANSWER to the CONTEXT.\n"
            "Rules:\n- Cite only from CONTEXT.\n- If information is missing or contradicted, mark as NOT VERIFIED.\n\n"
            "QUESTION:\n{question}\n\n"
            "ANSWER:\n{answer}\n\n"
            "CONTEXT:\n{context}\n\n"
            "Respond in JSON with keys: verdict(one of VERIFIED, NOT_VERIFIED, INSUFFICIENT_CONTEXT),\n"
            "evidence(short quotes from context), and notes(brief rationale)."
        )
        self.prompt = PromptTemplate(
            input_variables=["question", "answer", "context"], template=template
        )
        self.chain = self.prompt | self.llm

    def verify(self, question: str, answer: str, context_snippets: list[str]) -> str:
        ctx = "\n\n".join(context_snippets)
        out = self.chain.invoke({"question": question, "answer": answer, "context": ctx})
        return getattr(out, "content", str(out)).strip()
