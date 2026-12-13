"""Connect retrieval and grounded answer generation."""
from src.llm import FALLBACK_RESPONSE


class Chatbot:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def ask(self, question):
        question = question.strip()
        if not question:
            return {
                "answer": "Please enter a question.",
                "sources": [],
                "provider": None,
                "attempts": [],
            }

        sources = self.retriever.retrieve(question)
        if not sources:
            return {
                "answer": FALLBACK_RESPONSE,
                "sources": [],
                "provider": None,
                "attempts": [],
            }

        answer = self.llm.generate_answer(question, sources)
        return {
            "answer": answer,
            "sources": sources,
            "provider": self.llm.last_used_provider,
            "attempts": self.llm.last_attempts,
        }
