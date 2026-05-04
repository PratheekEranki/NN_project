# Attention-Based RAG Academic QA System

COMP/EECE 7/8740 Neural Networks | University of Memphis

A local Retrieval-Augmented Generation (RAG) project built around:
- FAISS document retrieval
- Mistral-7B-Instruct generation (4-bit quantized)
- Smart routing between document RAG, math/direct solve, web search, and fallback generation
- Gradio web UI with document upload and live re-indexing

## Current Features

- Document ingestion from PDF, TXT, and MD
- Chunking + embedding + FAISS indexing
- Smart router with 4 routes:
  1. RAG (document-grounded)
  2. Math/direct
  3. Web-grounded (DuckDuckGo via `ddgs`)
  4. Fallback Mistral answer
- Gradio app with:
  - Upload tab
  - Ask tab
  - Route badge and source panel
- Evaluation pipeline with BLEU, ROUGE, Token-F1, and Exact Match
- Run logs for CLI router sessions in `logs/`

## Project Structure

```text
NN_project/
|- app.py
|- router.py
|- retrieval_pipeline.py
|- generation.py
|- evaluation.py
|- requirements.txt
|- rag_index.faiss
|- rag_index.meta
|- evaluation_results.csv
|- evaluation_summary.json
|- documents/
|- uploaded_docs/
`- logs/
```

## Requirements

- Python 3.10+ recommended
- NVIDIA GPU recommended for Mistral 7B 4-bit
- Windows, Linux, or macOS

## Setup

### 1) Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

Important pinned UI dependency:
- `gradio==6.14.0`

## Run Modes

### A) Web UI (recommended)

```powershell
python app.py
```

Behavior:
- Loads the model and retriever
- Auto-selects an open port in `7860-7865`
- Opens the browser automatically

Then:
- Upload files in the `Upload Documents` tab
- Ask questions in the `Ask a Question` tab

### B) CLI Router

```powershell
python router.py
```

Behavior:
- Starts interactive Q/A in terminal
- Saves full stdout/stderr logs per run to `logs/router_run_YYYYMMDD_HHMMSS.log`

### C) Retrieval Pipeline Only

```powershell
python retrieval_pipeline.py ./documents
```

Behavior:
- Ingests files
- Chunks text
- Builds FAISS index
- Saves retriever artifacts

### D) Evaluation

```powershell
python evaluation.py
```

Outputs:
- `evaluation_results.csv`
- `evaluation_summary.json`

## Routing Logic

Router order in `router.py`:

1. Retrieve top chunk score from FAISS
2. If score >= `RETRIEVAL_THRESHOLD` (0.35), use RAG answer
3. Else if query looks like math, use direct Mistral math prompt
4. Else attempt web search with `ddgs`
5. If web context is sufficient, use web-grounded answer
6. Else fallback to general Mistral answer

## Indexing Notes

- `app.py` upload indexing writes to the saved retriever path used by the app.
- If you upload a small custom set, total vectors can drop from your original corpus size.
- Use `Clear All Documents` in UI to attempt restoring the baseline index from disk.

## Troubleshooting

### Port already in use

If `7860` is busy, `app.py` tries up to `7865` automatically.

If all are busy, free a port:

```powershell
netstat -ano | findstr :7860
taskkill /PID <pid> /F
```

### Web search returns empty results

Ensure `ddgs` is installed (not legacy `duckduckgo_search` usage):

```powershell
pip install ddgs
```

### Gradio compatibility issue

Keep this version:

```powershell
pip install "gradio==6.14.0"
```

### Slow first startup

First model load can take time due to model and tokenizer loading/caching.

## Metrics in Evaluation

- BLEU-1
- BLEU-4
- ROUGE-1
- ROUGE-2
- ROUGE-L
- Token F1
- Exact Match

Metrics are reported for both:
- RAG answers
- Baseline generation answers (no retrieval context)

## Notes

- For better Hugging Face download limits, set `HF_TOKEN` in your environment.
- Some startup warnings (for example Triton flop counter warnings) are non-fatal.
