# RAG Dataset Chatbot

## Project overview
A simple Retrieval-Augmented Generation (RAG) chatbot that answers questions using only a supplied college FAQ CSV dataset. It converts FAQ records into embeddings, retrieves semantically similar records with FAISS, and uses a language model to write an answer from the retrieved context.

The application supports **OpenAI, Gemini, and Groq**. You can select a primary LLM and a fallback LLM in the Streamlit sidebar. If the primary provider has an API error, returns an empty response, or says it cannot answer from the retrieved dataset context, the fallback provider is tried automatically.

## Features
- Loads and cleans the CSV with Pandas (empty and duplicate records are removed).
- Converts each FAQ row into one searchable document.
- Generates embeddings with Sentence Transformers.
- Uses FAISS inner-product search on normalized vectors (cosine similarity).
- Retrieves the top 3 records and rejects weak matches with a similarity threshold.
- Supports OpenAI, Gemini, and Groq LLM providers.
- Lets the user select primary and fallback LLM providers in the sidebar.
- Automatically retries with the fallback LLM when the primary fails or cannot answer from retrieved context.
- Shows which provider answered and basic failover details.
- Uses dataset-only instructions and the required fallback response when information is unavailable.
- Provides a Streamlit chat interface with conversation history, clear chat, and retrieved source records.

## Technology stack
Python, Pandas, Sentence Transformers, FAISS, OpenAI API, Google Gemini API, Groq API, and Streamlit.

## Project structure
```text
rag-dataset-chatbot/
│
├── data/
│   └── college_faq.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── chatbot.py
│
├── app.py
├── requirements.txt
├── README.md
├── test_report.md
└── .gitignore
```

## Installation
Python 3.10 or later is recommended.

1. Open a terminal in this project folder.
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
3. Activate it:
   - Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configure LLM API keys
Add the key for each provider you want to use. You only need keys for the primary and fallback providers you select. Never put real API keys in Python files or commit them to GitHub.

Windows PowerShell (current terminal session):
```powershell
$env:OPENAI_API_KEY="your_openai_api_key"
$env:GEMINI_API_KEY="your_gemini_api_key"
$env:GROQ_API_KEY="your_groq_api_key"
```

macOS/Linux:
```bash
export OPENAI_API_KEY="your_openai_api_key"
export GEMINI_API_KEY="your_gemini_api_key"
export GROQ_API_KEY="your_groq_api_key"
```

Optional model overrides (defaults are set in `src/llm.py`):

Windows PowerShell:
```powershell
$env:OPENAI_MODEL="gpt-6-luna"
$env:GEMINI_MODEL="gemini-3.8-flash"
$env:GROQ_MODEL="openai/gpt-oss-120b"
```

macOS/Linux:
```bash
export OPENAI_MODEL="gpt-6-luna"
export GEMINI_MODEL="gemini-3.8-flash"
export GROQ_MODEL="openai/gpt-oss-120b"
```

Use model IDs available to your account. You can change the defaults through these environment variables without editing the code.

## How LLM failover works
1. Select the **Primary LLM** in the Streamlit sidebar.
2. Select a different **Fallback LLM**, or choose `None` to disable automatic fallback.
3. Ask a question that has a relevant record in the FAQ dataset.
4. The primary model receives only the retrieved FAQ context and the user's question.
5. If the primary request fails, returns an empty response, or indicates that it cannot answer using the context, the app sends the same context and question to the fallback model.
6. The app displays which provider returned the answer. Expand **LLM failover details** to see whether the backup was used.

The fallback model is not called just because the first answer is short. It is called when the first provider errors, returns no text, or indicates that the retrieved context does not contain the answer. When FAISS finds no sufficiently relevant records, the app returns the required fallback immediately and does not call an LLM.

## Run the application
From the project root:
```bash
streamlit run app.py
```
The first launch downloads the Sentence Transformers model. An internet connection is required for this initial download and for LLM API requests.

## Sample questions
Supported examples:
- What courses are available?
- Which programs can students study?
- What is the admission process?
- Does the college help students find jobs?
- Does the college provide hostel facilities?

Unsupported examples (expected fallback):
- What is the hostel fee?
- What is the weather today?
- Does the college offer international scholarships?

Required fallback:
`I could not find this information in the provided dataset.`

## Notes and limitations
- `college_faq.csv` is a small demonstration dataset based on the example FAQ information in the assignment guide. It is not an externally verified college dataset. Replace it with the actual college dataset when supplied.
- The similarity threshold (`0.35`) is a starting value, not a universal setting. Evaluate it against your dataset and adjust it to balance missed matches and irrelevant retrieval.
- The LLM is instructed to use retrieved context only. Prompt instructions and retrieval thresholds reduce hallucinations but cannot guarantee that a model will never produce an unsupported statement. Check source records and complete the test report before submission.
- Automatic failover handles provider/API errors and clear no-answer responses. It does not independently prove that a fluent answer is factually correct. Grounding must still be evaluated against the displayed source records.
- FAISS index and embeddings are built in memory and cached by Streamlit. The index is rebuilt when the app cache is cleared.
