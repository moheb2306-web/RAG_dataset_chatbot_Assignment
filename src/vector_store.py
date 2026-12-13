"""A small FAISS cosine-similarity index."""
import faiss
import numpy as np


class VectorStore:
    def __init__(self, embeddings, documents):
        if len(embeddings) != len(documents):
            raise ValueError("Each embedding must have one matching document.")
        if len(documents) == 0:
            raise ValueError("Cannot create a vector index without documents.")

        vectors = np.asarray(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.documents = documents

    def search(self, query_embedding, top_k=3):
        count = min(top_k, len(self.documents))
        scores, indexes = self.index.search(
            np.asarray(query_embedding, dtype="float32"), count
        )
        results = []
        for score, index in zip(scores[0], indexes[0]):
            if index == -1:
                continue
            document = self.documents[int(index)].copy()
            document["score"] = float(score)
            results.append(document)
        return results
