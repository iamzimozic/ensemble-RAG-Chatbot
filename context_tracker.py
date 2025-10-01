from collections import deque
from typing import Deque, List, Tuple

from langchain_community.embeddings import HuggingFaceEmbeddings
import numpy as np


class ContextRetention:
    """
    Tracks and retrieves relevant dialogue history based on embedding similarity.
    """

    def __init__(self, max_turns: int = 50, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.history: Deque[Tuple[str, str]] = deque(maxlen=max_turns)
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)

    def add_turn(self, role: str, content: str) -> None:
        if content:
            self.history.append((role, content))

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def get_relevant_history(self, query: str, k: int = 3) -> List[Tuple[str, str]]:
        if not self.history:
            return []
        turns = list(self.history)
        contents = [c for _, c in turns]
        try:
            hist_vecs = np.array(self._embed(contents))
            q_vec = np.array(self.embeddings.embed_query(query))
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-9)
            hist_norm = hist_vecs / (np.linalg.norm(hist_vecs, axis=1, keepdims=True) + 1e-9)
            sims = (hist_norm @ q_vec)
            top_idx = np.argsort(-sims)[:k]
            return [turns[i] for i in top_idx]
        except Exception:
            # Fallback: return last k turns
            return turns[-k:]

    def format_history(self, query: str, k: int = 3) -> str:
        relevant = self.get_relevant_history(query, k=k)
        lines = [f"{role}: {content}" for role, content in relevant]
        return "\n".join(lines)
