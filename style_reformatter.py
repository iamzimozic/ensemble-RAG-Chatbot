from typing import Literal
from langchain.prompts import PromptTemplate
from langchain_core.runnables import Runnable


class StylisticReformatter:
    """
    Reformats text into different tones/styles using an LLM Runnable.
    """

    def __init__(self, llm_runnable: Runnable) -> None:
        if not llm_runnable:
            raise ValueError("llm_runnable is required")
        self.llm = llm_runnable
        template = (
            "You are a helpful paraphraser. Rewrite the input in the requested style.\n"
            "Keep meaning intact and avoid adding facts.\n\n"
            "Style: {style}\n\n"
            "Input:\n{input}\n\n"
            "Rewritten:" 
        )
        self.prompt = PromptTemplate(input_variables=["style", "input"], template=template)
        self.chain = self.prompt | self.llm

    def reformat(self, text: str, style: Literal["formal", "casual", "bullet_points"] = "formal") -> str:
        if not text:
            return "Error: empty text"
        if style == "bullet_points":
            style_hint = "bullet points"
        else:
            style_hint = style
        try:
            out = self.chain.invoke({"style": style_hint, "input": text})
            return getattr(out, "content", str(out)).strip()
        except Exception as e:
            return f"Error during reformatting: {e}"
