"""Convert FAQ rows into searchable text documents."""


def create_documents(data):
    """Create one searchable document per FAQ record."""
    documents = []
    for row_number, row in data.iterrows():
        question = row["question"]
        answer = row["answer"]
        documents.append({
            "id": str(row_number),
            "text": f"Question: {question}\nAnswer: {answer}",
            "question": question,
            "answer": answer,
        })
    return documents
