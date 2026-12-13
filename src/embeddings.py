"""Generate semantic embeddings with Sentence Transformers."""
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def encode_documents(self, texts):
        return self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")

    def encode_query(self, question: str):
        return self.model.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
