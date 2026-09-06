"""Single source of truth for model, index and chunking settings.

Both the ingestion pipeline (``src/ingest.py``) and the serving agent
(``src/agent.py``) import their embedding function from here. That is
deliberate: a BGE index is only queryable if documents and queries were
embedded under the same convention, and the cheapest way to guarantee that
is to give both sides exactly one code path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any

# --- Retrieval corpus -------------------------------------------------------

# The v3 index predates the citation metadata schema; lawapp-data is the one
# built by src/ingest.py and the only one the citation checks work against.
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "lawapp-data")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# --- Embeddings -------------------------------------------------------------

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
EMBEDDING_METRIC = "cosine"

# BAAI's own guidance for bge-*-en-v1.5 short-query/long-passage retrieval:
# prefix the QUERY with an instruction, leave the PASSAGE bare. Getting this
# asymmetric is the classic silent RAG failure - retrieval still "works", it
# just returns subtly worse neighbours, and nothing ever errors.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
BGE_PASSAGE_INSTRUCTION = ""

# --- Generation -------------------------------------------------------------
#
# Provider: Groq. Switched from Gemini because the free Gemini tier caps at 20
# requests per day per model, which is far below the ~130 calls one full
# evaluation run needs. The Gemini configuration is preserved below, commented
# out: to switch back, comment the Groq block and uncomment the Gemini one.

LLM_PROVIDER = "groq"
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_API_KEY_NAME = "GROQ_API_KEY"

# --- Gemini (previous provider), kept for reuse ------------------------------
# LLM_PROVIDER = "google"
# LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
# LLM_API_KEY_NAME = "GOOGLE_API_KEY"
# -----------------------------------------------------------------------------

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
# Caps the agent's tool-calling loop. Without a bound, a question the corpus
# cannot answer sends the agent searching repeatedly, and each retrieved passage
# is added to the context of the next call - one such question grew a single
# request past the provider's per-minute token ceiling. Roughly 4 searches.
AGENT_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "10"))
# Relevance gate: after retrieval, ask the model in isolation whether the
# passages actually answer the question. Judged as a standalone yes/no decision
# the model reliably rejects a topically-adjacent provision; asked to exercise
# the same restraint while composing an answer, it does not. Costs one extra
# call per search.
ANSWER_GATE_ENABLED = os.getenv("ANSWER_GATE_ENABLED", "true").lower() in {"1", "true", "yes"}

# --- Retrieval knobs (tunable from the eval harness) ------------------------

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))
# Characters of each passage shown to the model. Full text is still returned to
# callers as a tool artifact; this only bounds prompt size, which matters because
# provider token-per-minute caps are what throttle evaluation runs.
PASSAGE_CHAR_LIMIT = int(os.getenv("PASSAGE_CHAR_LIMIT", "1000"))
# When reranking is on we over-fetch, then cross-encode down to RETRIEVAL_K.
RETRIEVAL_FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "20"))
# A bi-encoder cannot tell "murder" from "culpable homicide NOT amounting to
# murder", nor "theft" from a neighbouring section that merely mentions theft.
# A cross-encoder scores query and passage jointly and fixes both. MiniLM is
# ~90MB rather than bge-reranker-base's ~1.1GB, which is small enough to keep
# on by default even on a free Hugging Face Space.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() in {"1", "true", "yes"}
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# --- Chunking ---------------------------------------------------------------

# Articles and sections are the natural retrieval unit for legal text, so the
# splitter is structure-first and only falls back to character splitting for
# units too long to embed well.
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "1200"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "150"))

# --- Sources ----------------------------------------------------------------


@dataclass(frozen=True)
class SourceSpec:
    """Describes one legal corpus and how its units are labelled."""

    key: str  # stable metadata value, e.g. "constitution"
    display_name: str  # "Constitution of India"
    unit_type: str  # "article" | "section"
    unit_label_prefix: str  # "Article" -> "Article 21"
    division_word: str  # "PART" | "CHAPTER"


SOURCES: dict[str, SourceSpec] = {
    "constitution": SourceSpec(
        key="constitution",
        display_name="Constitution of India",
        unit_type="article",
        unit_label_prefix="Article",
        division_word="PART",
    ),
    "bns": SourceSpec(
        key="bns",
        display_name="Bharatiya Nyaya Sanhita, 2023",
        unit_type="section",
        unit_label_prefix="Section",
        division_word="CHAPTER",
    ),
}


@dataclass
class IngestManifest:
    """Written next to the data dir so a later run can prove the index and the
    serving code agree on embedding model, instruction and chunking."""

    embedding_model: str = EMBEDDING_MODEL
    embedding_dim: int = EMBEDDING_DIM
    embedding_metric: str = EMBEDDING_METRIC
    query_instruction: str = BGE_QUERY_INSTRUCTION
    passage_instruction: str = BGE_PASSAGE_INSTRUCTION
    normalize_embeddings: bool = True
    max_chunk_chars: int = MAX_CHUNK_CHARS
    chunk_overlap_chars: int = CHUNK_OVERLAP_CHARS
    index_name: str = PINECONE_INDEX_NAME
    counts: dict[str, Any] = field(default_factory=dict)
    ingested_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- Credentials ------------------------------------------------------------


class MissingCredentials(RuntimeError):
    """Raised instead of calling st.stop(), so non-UI callers (ingest, eval)
    can handle it themselves."""


def load_credentials(require: tuple[str, ...] | None = None) -> dict[str, str]:
    """Read secrets from Streamlit secrets if available, else the environment.

    Hugging Face Space secrets arrive as environment variables, and importing
    st.secrets outside a Streamlit runtime can raise, so both are optional.
    """
    if require is None:
        require = (LLM_API_KEY_NAME, "PINECONE_API_KEY")

    found: dict[str, str] = {}

    try:  # Streamlit may not be installed (ingest-only environments) or running.
        import streamlit as st

        secrets = st.secrets
        for key in require:
            value = secrets.get(key)
            if value:
                found[key] = str(value)
    except Exception:
        pass

    for key in require:
        if not found.get(key):
            value = os.getenv(key)
            if value:
                found[key] = value

    missing = [key for key in require if not found.get(key)]
    if missing:
        raise MissingCredentials(
            f"Missing required credential(s): {', '.join(missing)}. "
            "Set them as environment variables, in .streamlit/secrets.toml, "
            "or under the Hugging Face Space's Settings -> Secrets."
        )
    return found


# --- Embeddings factory -----------------------------------------------------


def get_embeddings():
    """The one embedding function used by BOTH ingestion and retrieval.

    Wraps HuggingFaceEmbeddings so the BGE query instruction is applied to
    queries only, explicitly and visibly, rather than relying on the default
    baked into the deprecated HuggingFaceBgeEmbeddings class.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    class BGEEmbeddings(HuggingFaceEmbeddings):
        """bge-*-en-v1.5 asymmetric convention, stated in one place."""

        def embed_query(self, text: str) -> list[float]:
            return super().embed_query(BGE_QUERY_INSTRUCTION + text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if BGE_PASSAGE_INSTRUCTION:
                texts = [BGE_PASSAGE_INSTRUCTION + t for t in texts]
            return super().embed_documents(texts)

    return BGEEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
