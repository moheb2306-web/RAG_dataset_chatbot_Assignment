"""Streamlit interface for the RAG dataset chatbot with LLM failover."""
from pathlib import Path
import streamlit as st

from src.data_loader import load_dataset
from src.preprocessing import create_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm import LLM
from src.chatbot import Chatbot


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "college_faq.csv"
PROVIDERS = ["OpenAI", "Gemini", "Groq"]


@st.cache_resource(show_spinner="Loading dataset, embedding model, and vector index...")
def build_retriever():
    data = load_dataset(DATA_PATH)
    documents = create_documents(data)
    embedding_model = EmbeddingModel()
    vectors = embedding_model.encode_documents(
        [document["text"] for document in documents]
    )
    vector_store = VectorStore(vectors, documents)
    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        top_k=3,
        threshold=0.35,
    )
    return retriever, len(data)


st.set_page_config(page_title="College FAQ RAG Chatbot", page_icon="🎓")
st.title("🎓 College FAQ Chatbot")
st.caption("Ask questions using information available in the college FAQ dataset.")
st.info(
    "Answers are restricted to retrieved dataset records. When the primary LLM "
    "fails or cannot answer from the context, the selected fallback LLM is tried."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("LLM settings")
    primary_provider = st.selectbox("Primary LLM", PROVIDERS, index=0)
    fallback_choices = ["None"] + [
        provider for provider in PROVIDERS if provider != primary_provider
    ]
    default_fallback = "Gemini" if primary_provider != "Gemini" else "OpenAI"
    fallback_index = fallback_choices.index(default_fallback)
    fallback_choice = st.selectbox(
        "Fallback LLM",
        fallback_choices,
        index=fallback_index,
        help="This provider is called if the primary provider errors, returns an empty response, or cannot answer from the retrieved context.",
    )

    st.divider()
    st.subheader("About this project")
    st.write(
        "RAG pipeline using Pandas, Sentence Transformers, FAISS, and a selectable "
        "OpenAI, Gemini, or Groq language model."
    )
    st.caption("Configure the API keys as environment variables before asking questions.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

try:
    retriever, record_count = build_retriever()
    st.caption(f"Dataset loaded: {record_count} FAQ records")
except Exception as error:
    st.error(f"Could not initialize the chatbot: {error}")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("provider"):
            st.caption(f"Answered by: {message['provider']}")
        if message.get("attempts"):
            with st.expander("LLM failover details"):
                for attempt in message["attempts"]:
                    st.write(attempt)
        if message.get("sources"):
            with st.expander("Retrieved source records"):
                for source in message["sources"]:
                    st.write(f"Record {source['id']} · similarity {source['score']:.3f}")
                    st.write(source["text"])

question = st.chat_input("Ask a question about the college...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving dataset information and contacting the LLM..."):
            try:
                fallback_provider = None if fallback_choice == "None" else fallback_choice
                llm = LLM(
                    primary_provider=primary_provider,
                    fallback_provider=fallback_provider,
                )
                chatbot = Chatbot(retriever, llm)
                result = chatbot.ask(question)
                st.markdown(result["answer"])
                if result.get("provider"):
                    st.caption(f"Answered by: {result['provider']}")
                if result.get("attempts"):
                    with st.expander("LLM failover details"):
                        for attempt in result["attempts"]:
                            st.write(attempt)
                if result.get("sources"):
                    with st.expander("Retrieved source records"):
                        for source in result["sources"]:
                            st.write(
                                f"Record {source['id']} · similarity {source['score']:.3f}"
                            )
                            st.write(source["text"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "provider": result.get("provider"),
                    "attempts": result.get("attempts", []),
                    "sources": result.get("sources", []),
                })
            except Exception as error:
                message = f"All selected LLM attempts failed: {error}"
                st.error(message)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": message,
                    "provider": None,
                    "attempts": [],
                    "sources": [],
                })
