---
title: LawApp
emoji: ⚖️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
license: apache-2.0
short_description: Legal RAG agent grounded in the Constitution of India and the BNS
---

# ⚖️ LawApp — Legal Aid RAG Agent

LawApp is a Retrieval-Augmented Generation (RAG) chatbot that answers legal questions for citizens of India, grounded strictly in the **Constitution of India** and the **Bharatiya Nyaya Sanhita, 2023 (BNS)**. It combines a Google Gemini LLM with a Pinecone vector store of legal documents, orchestrated as a stateful tool-using agent built on LangChain / LangGraph, and served through a Streamlit chat interface.

Every answer names the Articles or Sections it relied on, and those citations are checked against what was actually retrieved before the answer is shown.

**🔗 Live Demo:** [https://huggingface.co/spaces/iamshubhshrma/LawApp](https://huggingface.co/spaces/iamshubhshrma/LawApp)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Building the Index](#building-the-index)
- [Prerequisites](#prerequisites)
- [Configuration & Secrets](#configuration--secrets)
- [Local Installation](#local-installation)
- [Deployment (Hugging Face Spaces)](#deployment-hugging-face-spaces)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Limitations & Disclaimer](#limitations--disclaimer)
- [License](#license)

---

## Overview

Citizens often struggle to interpret dense legal text. LawApp narrows that gap by letting users ask plain-language questions and receiving answers retrieved from and constrained to authoritative Indian legal sources. The agent is deliberately built to **refuse rather than hallucinate**: if the answer is not present in the retrieved context, it says so explicitly instead of inventing articles or clauses.

## Key Features

- **Grounded answers with verified citations** — responses are derived only from retrieved Constitution and BNS passages. Every `Article N` / `Section N` the model names is checked against the passages actually retrieved; unsupported citations are flagged in the UI rather than silently trusted.
- **Relevance gate** — after retrieval the model is asked, as a separate judgement, whether the passages answer *this* question. It reliably rejects a topically-adjacent provision that way, where prompt instructions and chapter metadata both failed to stop it.
- **Validated ingestion** — the pipeline loads Articles and Sections as whole units, and refuses to index rows whose declared number disagrees with the number written inside their own text. Serving one section's law under another section's citation is the one error no downstream check can catch, so it is stopped at the door.
- **Agentic retrieval** — a LangGraph agent decides when to call the `search_legal_docs` tool, and can scope the search to `constitution` or `bns` via metadata filtering. Candidates are over-fetched and reranked by a cross-encoder before reaching the model.
- **Per-session conversational memory** — `MemorySaver` checkpointing keyed by a per-browser-session thread id, so conversations never leak between visitors.
- **Streaming responses** — tokens render as the model produces them; tool-call chatter is filtered out.
- **Reproducible index** — `src/ingest.py` builds the vector store from the source CSVs and writes a manifest recording the embedding model, BGE instruction convention, chunking parameters and validation summary used for the current index.
- **Containerized** — ships with a Dockerfile (CPU-only torch, embedding model baked in) that runs as-is on Hugging Face Spaces.

## Architecture

```
                 ┌───────────────────────────┐
   User query    │      Streamlit UI          │
  ───────────▶   │   (src/streamlit_app.py)   │
                 │   per-session thread_id    │
                 └────────────┬──────────────┘
                              │  streamed tokens ▲
                              ▼                  │
                 ┌───────────────────────────┐   │
                 │   LangGraph Agent          │───┘
                 │   (src/agent.py)           │
                 │   + MemorySaver checkpoint │
                 └────────────┬──────────────┘
                   tool call  │   ▲ passages + citation labels
                              ▼   │
                 ┌───────────────────────────┐
                 │  search_legal_docs         │
                 │  k=5, optional source      │
                 │  filter, optional rerank   │
                 └────────────┬──────────────┘
                              ▼
        ┌──────────────────────────────────────────┐
        │  Pinecone Vector Store                    │
        │  index: lawapp-data        │
        │  embeddings: BAAI/bge-small-en-v1.5 (384) │
        └──────────────────────────────────────────┘
                              ▲
                              │ built by src/ingest.py
                 ┌───────────────────────────┐
                 │  Structure-aware chunker   │
                 │  (src/chunking.py)         │
                 │  Articles / Sections       │
                 └───────────────────────────┘

        Answer ──▶ verify_citations() ──▶ flagged if a cited
                                          Article/Section was
                                          never retrieved
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI / App framework | Streamlit |
| LLM | Groq `openai/gpt-oss-120b` (`langchain-groq`) — Gemini config retained, commented out |
| Agent orchestration | LangChain + LangGraph (`create_agent`, `MemorySaver`) |
| Vector database | Pinecone (`langchain-pinecone`) |
| Embeddings | HuggingFace BGE — `BAAI/bge-small-en-v1.5` (`langchain-huggingface`) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90MB) |
| Source parsing | `csv` (stdlib); `pypdf` for optional PDF/text sources |
| Runtime | Python 3.13 |
| Hosting | Hugging Face Spaces, Docker SDK (port 8501) |

## Project Structure

```
LawApp/
├── Dockerfile                # HF Spaces image (CPU torch, model pre-baked)
├── .dockerignore
├── .gitattributes            # LF line endings across platforms
├── requirements.txt          # Runtime dependencies (pinned to major versions)
├── requirements-ingest.txt   # Runtime + pypdf, for optional PDF sources
├── README.md                 # This file (also the HF Space card)
├── data/
│   └── README.md             # Source CSVs, known defects, how to build the index
└── src/
    ├── config.py             # Single source of truth: models, index, chunking
    ├── loaders.py            # CSV loading, normalisation and validation gate
    ├── pdf_titles.py         # Recovers authoritative titles from the official PDFs
    ├── chunking.py           # Chunking + structure-aware splitter for text sources
    ├── ingest.py             # Index build pipeline (CLI)
    ├── agent.py              # LangGraph agent, retrieval tool, citation checks
    └── streamlit_app.py      # Thin chat UI
```

`config.py` exists so that ingestion and serving cannot drift apart. Both import `get_embeddings()` from it, which guarantees the BGE query instruction is applied at query time and not at index time — an asymmetry that, if broken, degrades every search without ever raising an error.

## How It Works

1. **Ingestion** (`src/ingest.py`, `src/loaders.py`) — reads the source CSVs, repairs known export defects (ragged columns, redundant self-referencing prefixes, malformed ids), extracts marginal-note titles, validates the corpus, then splits over-long units with overlap and upserts under deterministic IDs (`constitution-art-21-c0`). Each chunk carries a contextual header in its own text so the embedding reflects what the passage is about. See [`data/README.md`](data/README.md) for the defect list and the `--on-conflict` policy.
2. **Credential loading** (`config.load_credentials`) — reads `GROQ_API_KEY` and `PINECONE_API_KEY` from Streamlit secrets, falling back to environment variables (where Hugging Face Space secrets live). Raises `MissingCredentials` rather than calling `st.stop()`, so non-UI callers can handle it.
3. **Agent construction** (`agent.build_agent`, cached in the UI via `@st.cache_resource`) — builds the chat model, the BGE embeddings and the Pinecone store, defines `search_legal_docs`, and compiles a LangGraph agent with `MemorySaver`.
4. **Retrieval** — `search_legal_docs` runs a similarity search (optionally filtered to one source, optionally reranked by a cross-encoder) and returns passages formatted with their citation labels. The raw chunk records travel back as a LangChain tool *artifact*, so callers can see exactly what was retrieved without searching twice.
5. **Chat loop** — user input goes to the agent under a per-session `thread_id`; tokens stream into the UI; the retrieved passages are read back from graph state and shown in a Sources expander.
6. **Citation verification** (`agent.verify_citations`) — every `Article N` / `Section N` in the answer is matched against the labels of the retrieved chunks. Anything unsupported is surfaced as a warning.

## Building the Index

This repository contains the pipeline, not the corpus. The sources are CSV
exports (one row per Article/Section); see [`data/README.md`](data/README.md)
for their layout, their known defects and how each is handled.

```bash
# Validate and chunk — no API keys, no cost.
python -m src.ingest --dry-run \
    --source constitution=data/Indian-constitution \
    --source bns=data/BNS

# Review the validation report, then ingest for real.
export PINECONE_API_KEY="your-pinecone-key"
python -m src.ingest --on-conflict trust-text \
    --source constitution=data/Indian-constitution \
    --source bns=data/BNS
```

The current corpus is **821 units → 1362 chunks** (463 Constitution articles /
729 chunks, 358 BNS sections / 633 chunks), with titles on **100%** of articles
and 96% of sections. BNS chunks also carry their chapter, which is what
distinguishes electoral bribery from bribery by a public servant.

The Constitution is ingested from the **official PDF**, not the CSV export: the
CSV predated several amendments and omitted Article 21A, the GST articles and
all of Part IXB, which the agent then answered from whichever indexed article
looked closest. Ingestion aborts by default when a
row's id disagrees with its own text; `--recreate` rebuilds from scratch and
`--limit N` indexes a subset for smoke tests.

## Prerequisites

- Python 3.13 (`pip install -r requirements-ingest.txt` for the ingestion extras)
- A **Groq API key** (or a Google AI key if you switch back to Gemini)
- A **Pinecone API key**. The index is created automatically by `src/ingest.py` if it does not exist (384 dimensions, cosine metric, serverless).

## Configuration & Secrets

Two secrets are required:

| Key | Purpose |
|-----|---------|
| `GROQ_API_KEY` | Authenticates the Groq LLM (`GOOGLE_API_KEY` if you switch back to Gemini) |
| `PINECONE_API_KEY` | Authenticates the Pinecone vector store |

Provide them via environment variables, a local `.streamlit/secrets.toml`, or (on Hugging Face) the Space's **Settings → Secrets**.

```toml
# .streamlit/secrets.toml
GROQ_API_KEY = "your-groq-key"
PINECONE_API_KEY = "your-pinecone-key"
```

Optional tuning knobs, all read from the environment (defaults in `src/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `PINECONE_INDEX_NAME` | `lawapp-data` | Target index |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Generation model |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `RETRIEVAL_K` | `5` | Passages returned per search |
| `RETRIEVAL_FETCH_K` | `20` | Candidates fetched before reranking |
| `RERANK_ENABLED` | `true` | Enable the cross-encoder reranker |
| `PASSAGE_CHAR_LIMIT` | `1000` | Characters of each passage shown to the model |
| `AGENT_RECURSION_LIMIT` | `10` | Caps the agent's search loop (~4 searches) |
| `ANSWER_GATE_ENABLED` | `true` | Verify retrieved passages answer the question before answering |
| `MAX_CHUNK_CHARS` | `1200` | Max chunk size before splitting a unit |
| `CHUNK_OVERLAP_CHARS` | `150` | Overlap when a unit is split |

Reranking is **on** by default. A bi-encoder cannot separate "murder" from "culpable homicide *not amounting to* murder"; the cross-encoder scores query and passage jointly and does. At ~90MB it is small enough to bake into the image, so it costs a one-off build step rather than a cold-start download.

## Local Installation

```bash
git clone https://huggingface.co/spaces/iamshubhshrma/LawApp
cd LawApp

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

export GROQ_API_KEY="your-groq-key"
export PINECONE_API_KEY="your-pinecone-key"

streamlit run src/streamlit_app.py
```

The app will be available at `http://localhost:8501`. You need a populated index first — see [Building the Index](#building-the-index).

## Deployment (Hugging Face Spaces)

The YAML front-matter at the top of this file configures the Space: Docker SDK, port 8501. On push, the Space builds the `Dockerfile` and serves the app. Add `GROQ_API_KEY` and `PINECONE_API_KEY` under the Space's **Settings → Secrets**.

```bash
docker build -t lawapp .
docker run -p 8501:8501 \
    -e GROQ_API_KEY -e PINECONE_API_KEY \
    lawapp
```

**Live:** [https://huggingface.co/spaces/iamshubhshrma/LawApp](https://huggingface.co/spaces/iamshubhshrma/LawApp)

## Usage

1. Open the app and you'll be greeted by the Legal Aid Assistant.
2. Type a legal question (e.g., *"What does Article 21 of the Indian Constitution guarantee?"* or *"What is the punishment for theft under the BNS?"*).
3. The agent retrieves relevant passages and answers in a neutral, professional tone, citing the provisions it used — or tells you when the corpus lacks an answer.
4. Expand **Sources** to read the exact passages behind the answer. A note under each answer confirms whether its citations were verified.

## Evaluation

Retrieval is measured against a hand-authored golden set of 66 questions, not
asserted. Through the agent: **Hit@1 0.722, Hit@3 0.972**, with a **1.00 refusal
recall**, a **0.00 unfounded-refusal rate** and a **0.00 unsupported-citation
rate**.

The set deliberately includes questions that *must be refused* — out-of-corpus,
adjacent-statute, prompt-injection and known corpus gaps — because refusal is
the property a legal assistant most needs to get right.

See **[EVALUATION.md](EVALUATION.md)** for the methodology, the reranking A/B
(and why its gain is not yet statistically significant), the failure analysis,
and what remains unmeasured.

```bash
python -m eval.run --tag reranked
```

## Limitations & Disclaimer

- Answers are limited to what the Pinecone index contains; coverage gaps produce "not enough information" responses by design.
- Citation verification confirms that a cited provision *was retrieved*. It does not confirm that the provision actually says what the answer claims — that requires the evaluation harness, not a regex.
- Retrieval quality depends on the embedding model and on how source documents were chunked and indexed.
- The BNS export carries no marginal notes, so BNS chunks are headed only by their section number. Titles are deliberately not LLM-generated — that would put fabricated text into the corpus that is meant to be ground truth. Constitution titles are parsed from the source at an 83% extraction rate; the rest are left blank rather than guessed.
- The source CSVs contain transcription defects (a transposed section pair, a mis-typed section number, one row split across columns). Those found so far are detected and handled at ingest; others may remain.
- LawApp is an informational tool and **not a substitute for professional legal advice**. Always consult a qualified lawyer for legal decisions.

## License

Licensed under the **Apache License 2.0**.
