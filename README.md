---
title: LawApp
emoji: 🚀
colorFrom: red
colorTo: red
sdk: docker
app_port: 8501
tags:
- streamlit
pinned: false
short_description: legal agent for the citizen of India
license: apache-2.0
app_file: lawApp.py
---

# ⚖️ LawApp — Legal Aid RAG Agent

LawApp is a Retrieval-Augmented Generation (RAG) chatbot that answers legal questions for citizens of India, grounded strictly in the **Constitution of India** and the **Bharatiya Nyaya Sanhita (BNS)**. It combines a Google Gemini LLM with a Pinecone vector store of legal documents, orchestrated as a stateful tool-using agent built on LangChain / LangGraph, and served through a Streamlit chat interface.

**🔗 Live Demo:** [https://huggingface.co/spaces/iamshubhshrma/LawApp](https://huggingface.co/spaces/iamshubhshrma/LawApp)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Prerequisites](#prerequisites)
- [Configuration & Secrets](#configuration--secrets)
- [Local Installation](#local-installation)
- [Deployment (Hugging Face Spaces)](#deployment-hugging-face-spaces)
- [Usage](#usage)
- [Limitations & Disclaimer](#limitations--disclaimer)
- [License](#license)

---

## Overview

Citizens often struggle to interpret dense legal text. LawApp narrows that gap by letting users ask plain-language questions and receiving answers retrieved from and constrained to authoritative Indian legal sources. The agent is deliberately built to **refuse to hallucinate**: if the answer is not present in the retrieved context, it says so explicitly rather than inventing articles or clauses.

## Key Features

- **Grounded answers** — responses are derived only from retrieved Constitution and BNS passages, with explicit refusal when context is insufficient.
- **Agentic retrieval** — a LangGraph agent decides when to call the `search_legal_docs` retrieval tool rather than blindly stuffing context.
- **Conversational memory** — `MemorySaver` checkpointing maintains per-thread conversation state across turns.
- **Streamlit chat UI** — a simple, familiar chat interface with persistent session history.
- **Flexible secret loading** — reads API keys from Streamlit secrets or environment variables, making it portable across local and Hugging Face environments.
- **Containerized** — ships with a Dockerfile for reproducible deployment; runs as-is on Hugging Face Spaces (Docker SDK).

## Architecture

```
                 ┌──────────────────────────┐
   User query    │      Streamlit UI         │
  ───────────▶   │   (src/streamlit_app.py)  │
                 └────────────┬─────────────┘
                              │ HumanMessage
                              ▼
                 ┌──────────────────────────┐
                 │   LangGraph Agent         │
                 │   create_agent(...)       │
                 │   + MemorySaver checkpoint│
                 └────────────┬─────────────┘
                   tool call  │   ▲ final answer
                              ▼   │
                 ┌──────────────────────────┐
                 │  search_legal_docs tool   │
                 │  similarity_search(k=4)   │
                 └────────────┬─────────────┘
                              ▼
        ┌─────────────────────────────────────────┐
        │  Pinecone Vector Store                    │
        │  index: indian-constitution-rag-v3        │
        │  embeddings: BAAI/bge-small-en-v1.5       │
        └─────────────────────────────────────────┘
                              ▲
                              │ reasoning / generation
                 ┌──────────────────────────┐
                 │  Google Gemini 2.5 Flash  │
                 │  (ChatGoogleGenerativeAI) │
                 └──────────────────────────┘
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI / App framework | Streamlit |
| LLM | Google Gemini 2.5 Flash (`langchain-google-genai`) |
| Agent orchestration | LangChain + LangGraph (`create_agent`, `MemorySaver`) |
| Vector database | Pinecone (`langchain-pinecone`) |
| Embeddings | HuggingFace BGE — `BAAI/bge-small-en-v1.5` (`sentence-transformers`) |
| Async support | `nest-asyncio` |
| Runtime | Python 3.13 |
| Hosting | Hugging Face Spaces (port 8501) |

## Project Structure

```
LawApp/
├── requirements.txt        # Python dependencies
├── README.md               # This file (also serves as the HF Space card)
├── .gitattributes          # Git LFS rules for model/binary artifacts
└── src/
    └── streamlit_app.py    # Entire application: credential loading, agent, UI
```

## How It Works

1. **Credential loading** (`load_credentials`) — attempts to read `GOOGLE_API_KEY` and `PINECONE_API_KEY` from `st.secrets`, falling back to environment variables (where Hugging Face Space secrets live). The app stops with a clear error if keys are missing.
2. **Agent construction** (`get_legal_agent`, cached via `@st.cache_resource`):
   - Initializes the Gemini chat model and BGE embeddings.
   - Connects to the Pinecone index `indian-constitution-rag-v3`.
   - Defines `search_legal_docs`, a tool that runs a top-`k=4` similarity search over the legal corpus.
   - Builds a system prompt enforcing strict, context-only, non-hallucinating legal answers.
   - Compiles a LangGraph agent with `MemorySaver` for stateful conversation.
3. **Chat loop** — user input is wrapped as a `HumanMessage` and passed to `app.invoke` with a `thread_id` config so memory persists per session. The final agent message is extracted (handling both string and structured/list content) and rendered in the chat.

## Prerequisites

- Python 3.13
- A **Google AI / Gemini API key**
- A **Pinecone API key** and a populated index named `indian-constitution-rag-v3` using `BAAI/bge-small-en-v1.5` embeddings (dimension 384)

> Note: This repository contains the application code. The Pinecone index must be pre-populated with embedded Constitution and BNS documents for retrieval to return results.

## Configuration & Secrets

The app expects two secrets:

| Key | Purpose |
|-----|---------|
| `GOOGLE_API_KEY` | Authenticates the Gemini LLM |
| `PINECONE_API_KEY` | Authenticates the Pinecone vector store |

Provide them via environment variables, a local `.streamlit/secrets.toml`, or (on Hugging Face) the Space's **Settings → Secrets**.

```toml
# .streamlit/secrets.toml
GOOGLE_API_KEY = "your-google-key"
PINECONE_API_KEY = "your-pinecone-key"
```

## Local Installation

```bash
git clone https://huggingface.co/spaces/iamshubhshrma/LawApp
cd LawApp

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

export GOOGLE_API_KEY="your-google-key"
export PINECONE_API_KEY="your-pinecone-key"

streamlit run src/streamlit_app.py
```

The app will be available at `http://localhost:8501`.

## Deployment (Hugging Face Spaces)

This repository is configured to deploy directly to Hugging Face Spaces (see the YAML front-matter at the top of this README). On push, the Space builds and serves the app on port `8501`. Add `GOOGLE_API_KEY` and `PINECONE_API_KEY` under the Space's **Settings → Secrets**.

**Live:** [https://huggingface.co/spaces/iamshubhshrma/LawApp](https://huggingface.co/spaces/iamshubhshrma/LawApp)

## Usage

1. Open the app and you'll be greeted by the Legal Aid Assistant.
2. Type a legal question (e.g., *"What does Article 21 of the Indian Constitution guarantee?"* or *"What is the punishment for theft under the BNS?"*).
3. The agent retrieves relevant passages and responds in a neutral, professional legal tone — or tells you when the context lacks an answer.

## Limitations & Disclaimer

- Answers are limited to whatever the Pinecone index contains; coverage gaps lead to "not enough information" responses by design.
- LawApp is an informational tool and **not a substitute for professional legal advice**. Always consult a qualified lawyer for legal decisions.
- Retrieval quality depends on the embedding model and how the source documents were chunked and indexed.

## License

Licensed under the **Apache License 2.0**.
