# ResumeFit

A RAG-based resume and job compatibility analyzer that runs locally, with no paid APIs.

**Live demo:** https://rag-based-resume-fit.streamlit.app/

## Features
- Explainable compatibility score, matching and not-demonstrated skills, evidence and suggestions
- Conversational RAG chat with visible retrieved evidence
- Resume improvement buttons

## Stack
Python 3.11, Streamlit, LangChain, ChromaDB (in memory), all-MiniLM-L6-v2, Ollama `llama3.2:3b`, PyMuPDF, python-dotenv.

## Structure
`app.py` interface, `rag.py` both pipelines, `scoring.py` scoring, `sample/` fictional data, `tests/` tests.

## Run on Windows
Install [Python 3.11](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download), then:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull llama3.2:3b
.venv\Scripts\python -m streamlit run app.py
```

Or double-click `run_windows.bat`. The first run needs internet to download the models.

## Architecture
```mermaid
flowchart LR
  A[PDF and job text] --> B[Clean and chunk] --> C[MiniLM embeddings] --> D[(ChromaDB)]
  D --> E[Retrieval] --> S[Scoring]
  Q[Question] --> C2[Question embedding] --> D
  E --> P[LangChain prompt] --> L[Ollama] --> R[Grounded answer]
```

**Pipeline 1, ingestion and retrieval:** text is extracted, chunked, embedded and stored in a per-session collection; each job requirement retrieves its closest resume chunk.

**Pipeline 2, conversational RAG:** the question (plus the previous one) is embedded, resume and job chunks are retrieved, and sent with the score summary and recent history to the model.

## Score
`score = 70% skill coverage + 30% semantic coverage`
- Skill coverage: weighted share of job skills (from a fixed list) found in the resume. Preferred skills count half.
- Semantic coverage: each requirement's best cosine similarity, mapped from 0.2–0.6 to 0–1, weighted the same way.
- With no recognised skills, semantic coverage is the whole score.

These thresholds are heuristics. The score is not a hiring probability.

## Privacy
Documents stay in memory under a random per-session collection. Replaced data is deleted immediately; abandoned data is removed when a new analysis runs after one hour, or on restart.

## Deployment (not tested)
A hosted app cannot reach Ollama on your laptop. Try [Streamlit Community Cloud](https://share.streamlit.io):
1. Push to GitHub, create an app, choose `app.py` and Python 3.11.
2. In Advanced settings, Secrets, add `LLM_PROVIDER = "transformers"`.

This runs a very small model (SmolLM2-135M) inside the app. Its answers are much weaker than llama3.2, and the free memory limit may still be exceeded. Hugging Face Spaces is an alternative, but free hosting of Docker apps there was reported to require a paid PRO plan in 2026.

## Limitations
Keyword skill matching misses synonyms and ignores negation; scanned PDFs are not supported; small models can make mistakes, so check every rewrite.

## Future improvements
Larger skill list, OCR, DOCX upload.

## Tests
```powershell
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest
```
Tests use stand-in embeddings and a stand-in LLM, so they do not test the real models.
