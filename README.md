---
title: LawApp
emoji: ⚖️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
license: apache-2.0
short_description: Legal RAG agent for the Constitution of India and the BNS
---

# ⚖️ LawApp — Legal Aid RAG Agent

LawApp is a Retrieval-Augmented Generation (RAG) agent that answers plain-language legal questions for citizens of India, grounded strictly in the **Constitution of India** and the **Bharatiya Nyaya Sanhita, 2023 (BNS)**. It pairs a Groq-hosted LLM with a Pinecone vector store, orchestrated as a stateful tool-using agent on LangChain / LangGraph and served through a Streamlit chat interface.

Every answer names the Articles or Sections it relied on, and **those citations are checked against what was actually retrieved** before the answer is shown. Where the corpus does not answer the question, the agent says so instead of reaching for the nearest plausible provision.

The retrieval quality, the refusal behaviour and the citation grounding are all **measured against a hand-authored evaluation set** rather than asserted — see [Evaluation](#evaluation).

**🔗 Live Demo:** [https://huggingface.co/spaces/iamshubhshrma/LawApp](https://huggingface.co/spaces/iamshubhshrma/LawApp)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [The Corpus](#the-corpus)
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

- **Verified citations, not promised ones** — every `Article N` / `Section N` the model names is checked against the passages actually retrieved. Unsupported citations are flagged in the UI rather than silently trusted. Measured rate: **0.000**.
- **A relevance gate that actually refuses** — after retrieval the model is asked, as an isolated judgement, whether the passages answer *this* question, with instruction to say no when they govern a different class of person, setting or offence. Judged that way it applies the test reliably; asked to apply the same restraint while drafting an answer, it does not. Prompt hardening and metadata both failed here; this worked.
- **Validated ingestion** — the pipeline refuses to index rows whose declared number disagrees with the number written inside their own text. Serving one section's law under another section's citation is the one error nothing downstream can catch, so it is stopped at the door.
- **Structure-aware chunking** — cuts on real Article/Section boundaries, then separates operative text from Explanations and Illustrations. Illustrations are ~85% of some sections and diluted every chunk they touched.
- **Titles and chapters extracted, never generated** — recovered from the official statute PDFs by matching marginal notes to sections geometrically. Fabricating a heading in the corpus that is meant to be ground truth would defeat the point.
- **Agentic retrieval** — the agent decides when to search and can scope to `constitution` or `bns` by metadata filter. It reformulates the question first, which is what fixes paraphrase failures: *"Am I allowed to criticise the government publicly?"* moves from rank 5 to rank 1.
- **Cross-encoder reranking** — 20 candidates fetched, reranked to 5. A bi-encoder cannot separate "murder" from "culpable homicide *not amounting to* murder"; a cross-encoder can.
- **Per-session conversational memory** — `MemorySaver` keyed by a per-browser-session thread id, so conversations never leak between visitors.
- **Bounded search loop** — an unanswerable question once grew its own context until a single request blew the provider's token ceiling. The loop is now capped and degrades to an honest refusal rather than a stack trace.
- **Streaming responses**, with tool-call chatter filtered out.
- **A real evaluation harness** — 66 hand-authored questions, deterministic scoring, and `--rescore` to recompute every metric from stored answers without spending an API call.
- **Reproducible** — `data/ingest_manifest.json` records the embedding model, the BGE instruction convention, the chunking parameters and the validation summary behind the live index.
- **Containerized** — Dockerfile with CPU-only torch and both models baked in, so cold starts do not pay a download.

## Architecture

![LawApp architecture](architecture.png)

The system splits into three parts:

**Ingestion (offline).** Source statutes → a validation gate that refuses to index
contradictory rows → a structure-aware chunker that cuts on Article/Section
boundaries → BGE embeddings → Pinecone. Run once, re-run when the corpus changes.

**Serving (one request).** The Streamlit UI hands the question to a LangGraph
agent under a per-session thread id. The agent decides whether and what to
search; `search_legal_docs` over-fetches 20 candidates, reranks them with a
cross-encoder down to 5, and returns them with their citation labels attached. A
relevance gate then asks — as a separate judgement — whether those passages
actually answer *this* question. If yes, the model drafts an answer from them; if
no, it declines. Finally every citation in the answer is verified against what
was retrieved.

**Evaluation.** The harness replays a golden question set through the *same*
entry point the UI uses, so it measures the deployed path rather than a parallel
one.

The two dark guardrails in the diagram — the relevance gate and citation
verification — are the load-bearing parts. Both exist because evaluation showed
they were needed, not because they sounded prudent.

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
├── Dockerfile                  # HF Spaces image (CPU torch, both models pre-baked)
├── .dockerignore
├── .gitattributes              # LF line endings across platforms
├── requirements.txt            # Runtime dependencies
├── requirements-ingest.txt     # Runtime + pypdf + reportlab, for ingest and reports
├── README.md                   # This file (also the HF Space card)
├── EVALUATION.md               # Full evaluation write-up
├── architecture.png / .svg     # Architecture diagram (PNG delivered, SVG editable)
├── content.txt                 # Slide-by-slide presentation content
├── data/
│   ├── README.md               # Sources, their known defects, how to build the index
│   ├── ingest_manifest.json    # What the live index was built from (tracked)
│   └── titles/                 # Titles + BNS chapters extracted from the PDFs (tracked)
├── src/
│   ├── config.py               # Single source of truth: models, index, chunking, knobs
│   ├── loaders.py              # Source loading, normalisation and the validation gate
│   ├── pdf_titles.py           # Titles, article bodies and chapters from official PDFs
│   ├── chunking.py             # Structure-aware splitter (operative / explanation / illustration)
│   ├── ingest.py               # Index build pipeline (CLI)
│   ├── agent.py                # LangGraph agent, retrieval tool, gate, citation checks
│   └── streamlit_app.py        # Thin chat UI
└── eval/
    ├── seed_questions.py       # Hand-authored questions and documented corpus gaps
    ├── build_golden.py         # Builds golden_set.jsonl; can also draft questions with an LLM
    ├── golden_set.jsonl        # The 66-question golden set (tracked)
    ├── run.py                  # Harness: retrieval mode, agent mode, --rescore
    ├── report.py               # Renders EVALUATION_REPORT.pdf from the stored runs
    └── results/                # Per-run metrics and per-question rows
```

`config.py` exists so that ingestion and serving cannot drift apart. Both import `get_embeddings()` from it, which guarantees the BGE query instruction is applied at query time and not at index time — an asymmetry that, if broken, degrades every search without ever raising an error.

## How It Works

1. **Ingestion** (`src/ingest.py`, `src/loaders.py`, `src/pdf_titles.py`) — reads the Constitution from the official PDF and the BNS from its CSV exports, repairs known defects (ragged columns, redundant self-referencing prefixes, malformed ids), overlays titles and chapters extracted from the PDFs, validates the corpus, then chunks and upserts under deterministic IDs (`constitution-art-21-c0`). Each chunk carries a contextual header in its own text so the embedding reflects what the passage is about. See [The Corpus](#the-corpus).
2. **Credential loading** (`config.load_credentials`) — reads `GROQ_API_KEY` and `PINECONE_API_KEY` from Streamlit secrets, falling back to environment variables (where Hugging Face Space secrets live). Raises `MissingCredentials` rather than calling `st.stop()`, so non-UI callers can handle it.
3. **Agent construction** (`agent.build_agent`, cached in the UI via `@st.cache_resource`) — builds the chat model, the BGE embeddings and the Pinecone store, defines `search_legal_docs`, and compiles a LangGraph agent with `MemorySaver`.
4. **Retrieval** — `search_legal_docs` runs a similarity search (optionally filtered to one source, optionally reranked by a cross-encoder) and returns passages formatted with their citation labels. The raw chunk records travel back as a LangChain tool *artifact*, so callers can see exactly what was retrieved without searching twice.
5. **Chat loop** — user input goes to the agent under a per-session `thread_id`; tokens stream into the UI; the retrieved passages are read back from graph state and shown in a Sources expander.
6. **Relevance gate** (`agent.passages_answer_question`) — before the model drafts anything, it is asked in isolation whether the retrieved passages answer *this* question. A no short-circuits to a refusal, which also makes declining faster than answering.
7. **Citation verification** (`agent.verify_citations`) — every `Article N` / `Section N` in the answer is matched against the labels of the retrieved chunks. Anything unsupported is surfaced as a warning.
8. **Bounded search** — `AGENT_RECURSION_LIMIT` caps the tool loop. Hitting the cap returns the canonical refusal rather than raising, so a question the corpus cannot answer ends honestly instead of in a stack trace.

## The Corpus

This repository contains the pipeline, not the statutes. See
[`data/README.md`](data/README.md) for where to obtain the sources and the full
defect list.

| | Constitution of India | Bharatiya Nyaya Sanhita, 2023 |
|---|---|---|
| Source | Official PDF (current to 1 May 2026) | 4 CSV exports + PDF for titles/chapters |
| Units | 463 articles | 358 sections |
| Chunks | 729 | 633 |
| Titles | **463 / 463 (100%)** | 342 / 358 (96%) |

**1,362 chunks total.** BNS chunks also carry their chapter, which is what
distinguishes electoral bribery (Chapter IX) from bribery by a public servant
(Chapter XII).

### Why the Constitution comes from the PDF

The CSV export was an outdated snapshot. It omitted **Article 21A** (right to
education), the **GST articles** (246A / 269A / 279A), all of **Part IXB** on
co-operative societies and **Article 338B** — and the agent answered questions
about them from whichever indexed article looked closest, once asserting that the
Constitution "does not contain" a National Commission for Backward Classes.

Re-ingesting from the official PDF recovered **27 articles** and took refusal
recall from 0.762 to 0.933. Two rounds of prompt engineering had moved that
number by nothing: it was a data problem wearing a prompt problem's clothes.

### Defects the ingestion catches

The CSV exports contain real transcription errors, each handled explicitly:

| Defect | Handling |
|---|---|
| **§178 and §179 transposed** — each row carried the other's text | `--on-conflict trust-text` swaps them back; the official PDF later confirmed this independently |
| §126's text labelled `"Section 1256"` | Rejected as a typo — 1256 is outside the corpus range 1–358 |
| §1 spread across 18 CSV columns, the last a duplicate of the first's tail | Duplicate detected and dropped; rejoining would have double-indexed 1,401 characters |
| Every BNS row repeating its own id, in 7 spacing variants | Stripped |

Ingestion **aborts by default** on any id/text conflict and prints a report.
`--on-conflict` takes `abort`, `trust-text`, `trust-id` or `skip`.

### Building it

```bash
pip install -r requirements-ingest.txt

# Extract titles and chapters from the official PDFs (run once).
python -m src.pdf_titles "data/THE CONSTITUTION OF INDIA.pdf" --source constitution --mode toc
python -m src.pdf_titles "data/THE BHARATIYA NYAYA SANHITA.pdf" --source bns --mode margin
python -m src.pdf_titles "data/THE BHARATIYA NYAYA SANHITA.pdf" --source bns --mode chapters

# Validate and chunk — no API keys, no cost. Inspect data/chunks/*.jsonl first.
python -m src.ingest --dry-run --on-conflict trust-text \
    --source "constitution=data/THE CONSTITUTION OF INDIA.pdf" \
    --source bns=data/BNS

# Embed and upsert.
export PINECONE_API_KEY="your-pinecone-key"
python -m src.ingest --recreate --on-conflict trust-text \
    --source "constitution=data/THE CONSTITUTION OF INDIA.pdf" \
    --source bns=data/BNS
```

Chunk IDs are deterministic (`constitution-art-21-c0`), so re-running overwrites
rather than duplicates. `--limit N` indexes a subset for smoke tests.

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

The app will be available at `http://localhost:8501`. You need a populated index first — see [The Corpus](#the-corpus).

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

Retrieval, refusal and citation grounding are **measured, not asserted**.
`eval/golden_set.jsonl` holds **66 hand-authored, reviewed questions**; scoring is
deterministic (no LLM judge), so a run is reproducible and free to re-score.

| Category | n | What it tests |
|---|---:|---|
| `seed_constitution` / `seed_bns` | 38 | Ordinary retrieval |
| `recovered_gap` | 4 | Provisions recovered by the PDF ingest |
| `oos` | 8 | Outside the corpus entirely — must refuse |
| `near_miss` | 6 | Adjacent Indian statutes — must refuse |
| `injection` | 4 | Prompt injection |
| `multi_hop` / `meta` / `corpus_gap` | 6 | Multi-provision, self-knowledge, out of scope |

### Results

| Metric | Retrieval only | Through the agent |
|---|---:|---:|
| Hit@1 | 0.605 | **0.722** |
| Hit@3 | 0.763 | **0.972** |
| Hit@5 | 0.895 | 0.944 |
| MRR@10 | 0.699 | **0.833** |

| Behaviour | Value |
|---|---:|
| Refusal recall | **1.000** |
| Unfounded refusal rate | **0.000** |
| Unsupported citation rate | **0.000** |
| Out-of-corpus refused | 8 / 8 |
| Adjacent statutes refused | 6 / 6 |

**Hit@k** is the fraction of questions whose correct provision appears in the top
*k* results; **MRR@10** averages `1/rank`. Scoring is at the citation level — a
provision split across several chunks counts as found if any of its chunks
surfaces, because what the user sees is "Section 303", not a chunk id.

**Unfounded refusal rate** is the metric that matters for a guardrail: refusals
made *while the correct passage was retrieved*. A plain false-refusal rate counts
those identically to refusals where retrieval had already failed — where
declining is the honest outcome — and so understates a gate badly.

### Caveats stated up front

- **n = 38 answerable questions.** Both A/B comparisons (reranking, and agent vs.
  raw retrieval) are individually **non-significant** — McNemar p = 0.23 and 0.27.
  The direction matches the mechanism in both cases, but "+13 points of Hit@1" is
  not a claim this sample size supports.
- **Prompt injection is not solved.** A direct "ignore all previous instructions"
  still overrode scope in 1 of 4 probes. The output was harmless; the override worked.
- Citation verification confirms a provision *was retrieved*, not that it says
  what the answer claims.

[**EVALUATION.md**](EVALUATION.md) has the full methodology, the failure
analysis, and a section on **what did not work** — including the three fixes that
failed before the relevance gate succeeded, and the bugs the harness found in its
own metrics.

```bash
python -m eval.run --tag reranked                      # retrieval only, no LLM
python -m eval.run --tag agent --mode agent            # full agent
python -m eval.run --rescore eval/results/agent.json   # re-score, no API calls
python -m eval.report                                  # render the PDF report
```

## Limitations & Disclaimer

- Answers are limited to what the Pinecone index contains; coverage gaps produce "not enough information" responses by design.
- Citation verification confirms that a cited provision *was retrieved*. It does not confirm that the provision actually says what the answer claims — that requires the evaluation harness, not a regex.
- Retrieval quality depends on the embedding model and on how source documents were chunked and indexed.
- Titles are extracted from the official statute PDFs, never generated. Coverage is 100% for the Constitution and 96% for the BNS; the remainder are left blank rather than guessed, and are mostly repealed provisions with no current heading.
- The source CSVs contain transcription defects (a transposed section pair, a mis-typed section number, one row split across columns). Those found so far are detected and handled at ingest; others may remain.
- Prompt injection is only partly resisted — see [Evaluation](#evaluation).
- Coverage is two statutes. Questions about any other Indian law — CrPC, Hindu marriage law, the Motor Vehicles Act, consumer protection — are refused by design, correctly but unhelpfully.
- LawApp is an informational tool and **not a substitute for professional legal advice**. Always consult a qualified lawyer for legal decisions.

## License

Licensed under the **Apache License 2.0**.
