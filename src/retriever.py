"""Retrieve FAQ records and reject weak matches."""


class Retriever:
    def __init__(self, embedding_model, vector_store, top_k=3, threshold=0.35):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.threshold = threshold

    def retrieve(self, question):
        query_embedding = self.embedding_model.encode_query(question)
        results = self.vector_store.search(query_embedding, self.top_k)
        if not results or results[0]["score"] < self.threshold:
            return []
        return [item for item in results if item["score"] >= self.threshold]
