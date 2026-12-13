# Test Report — RAG Dataset Chatbot

## Test setup
- Dataset: `data/college_faq.csv` (6 demonstration FAQ records).
- Retrieval: Sentence Transformers + FAISS, top-k = 3, initial similarity threshold = 0.35.
- LLM providers: OpenAI, Gemini, and Groq (selectable primary and fallback).
- Required fallback: `I could not find this information in the provided dataset.`

## Dataset and grounding test cases
Run these questions in the Streamlit app after configuring API keys for the selected providers. Record the actual answer and mark Pass/Fail after checking the retrieved source and grounding.

| Test | User question | Expected result | Actual result | Status |
|---:|---|---|---|---|
| 1 | What courses are available? | B.Tech, MBA, and MCA | Pending execution | Pending |
| 2 | What is the admission process? | Entrance examination and application process | Pending execution | Pending |
| 3 | Does the college provide hostel facilities? | Yes, hostel facilities are available | Pending execution | Pending |
| 4 | Which programs can students study? | Retrieve the courses record; answer B.Tech, MBA, and MCA | Pending execution | Pending |
| 5 | What is the placement support? | The college provides placement assistance | Pending execution | Pending |
| 6 | What is the weather today? | Exact fallback response | Pending execution | Pending |
| 7 | What scholarships are available? | Exact fallback if no scholarship information is retrieved | Pending execution | Pending |
| 8 | Explain the admission procedure. | Retrieve admission process information | Pending execution | Pending |
| 9 | What is the hostel fee? | Exact fallback response | Pending execution | Pending |
| 10 | Does the institution help students find jobs? | Retrieve placement assistance information | Pending execution | Pending |

## LLM failover test cases
These tests verify the provider fallback behavior. To test failover without making real API calls, simulate the primary provider failure/no-answer in a unit test or temporarily use an invalid primary key while keeping the fallback key valid.

| Test | Primary provider behavior | Fallback provider | Expected result | Actual result | Status |
|---:|---|---|---|---|---|
| 11 | OpenAI request returns an API error | Gemini | Gemini is called and its grounded answer is displayed | Pending execution | Pending |
| 12 | Gemini returns the required no-answer response | Groq | Groq is called with the same retrieved context | Pending execution | Pending |
| 13 | Groq returns an empty response | OpenAI | OpenAI is called and its grounded answer is displayed | Pending execution | Pending |
| 14 | Primary provider returns a valid answer | Any configured fallback | Fallback is not called | Pending execution | Pending |
| 15 | Both selected providers fail | Primary + fallback | Clear error is displayed; no fabricated answer is returned | Pending execution | Pending |

## Evaluation procedure
For each dataset question:
1. Check whether the correct FAQ source record appears under **Retrieved source records**.
2. Check whether the answer is supported by the retrieved record.
3. For unsupported questions, confirm the exact fallback response.

For each failover question:
1. Confirm the primary provider was attempted first.
2. Confirm the fallback is called only after an API error, empty response, or clear no-answer response.
3. Confirm both providers receive the same retrieved dataset context.
4. Confirm the UI identifies the provider that returned the answer.

Mark Pass only after the behavior has been run and verified. Do not report tests as passed before execution.

## Results summary
- Dataset test cases: 10
- Failover test cases: 5
- Passed: Not yet evaluated
- Failed: Not yet evaluated
- Overall result: Pending execution
