"""Streamlit chat UI for the legal RAG agent.

Deliberately thin: everything substantive lives in src/agent.py so the
evaluation harness exercises the same code path the user does.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

# Allow `streamlit run src/streamlit_app.py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import (  # noqa: E402
    build_agent,
    retrieved_from_state,
    stream_answer,
    verify_citations,
)
from src.config import (  # noqa: E402
    LLM_API_KEY_NAME,
    LLM_MODEL,
    MissingCredentials,
    PINECONE_INDEX_NAME,
    RERANK_ENABLED,
    RETRIEVAL_K,
    load_credentials,
)

GREETING = (
    "Hello. I am a legal information assistant grounded in the **Constitution of "
    "India** and the **Bharatiya Nyaya Sanhita, 2023**. Ask a question and I will "
    "answer from those texts, citing the Articles or Sections I relied on."
)
DISCLAIMER = (
    "This tool provides legal *information*, not legal advice, and is limited to "
    "the two texts indexed. Consult a qualified advocate before acting."
)

st.set_page_config(page_title="Legal Aid RAG Agent", page_icon="⚖️", layout="centered")


@st.cache_resource(show_spinner="Loading models and connecting to the index...")
def get_agent():
    """Built once per server process. Conversation isolation comes from a
    per-session thread_id, not from separate agent instances."""
    creds = load_credentials()
    graph, _ = build_agent(
        llm_api_key=creds[LLM_API_KEY_NAME],
        pinecone_api_key=creds["PINECONE_API_KEY"],
    )
    return graph


def render_sources(records: list[dict]) -> None:
    """Show the retrieved passages behind an answer, so a reader can check it."""
    if not records:
        return
    with st.expander(f"Sources ({len(records)} passages retrieved)"):
        for record in records:
            label = record.get("unit_label") or "Passage"
            title = record.get("title") or ""
            st.markdown(f"**{label}**" + (f" — {title}" if title else ""))
            st.caption(record.get("division") or record.get("source", ""))
            st.text(record.get("text", "")[:900])


def reset_conversation() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


# --- Session state ----------------------------------------------------------

# One thread per browser session. Previously this was a hardcoded constant,
# which meant every visitor shared one LangGraph memory thread.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]

# --- Chrome -----------------------------------------------------------------

st.title("⚖️ Legal Aid RAG Agent")
st.caption("Grounded in the Constitution of India and the Bharatiya Nyaya Sanhita, 2023.")

with st.sidebar:
    st.subheader("Session")
    st.button("New conversation", on_click=reset_conversation, use_container_width=True)
    st.caption(f"Thread `{st.session_state.thread_id[:8]}`")

    st.subheader("Configuration")
    st.caption(
        f"**Model** `{LLM_MODEL}`  \n"
        f"**Index** `{PINECONE_INDEX_NAME}`  \n"
        f"**Passages per search** `{RETRIEVAL_K}`  \n"
        f"**Reranking** `{'on' if RERANK_ENABLED else 'off'}`"
    )
    st.info(DISCLAIMER, icon="⚠️")

try:
    agent = get_agent()
except MissingCredentials as exc:
    st.error(f"🔑 {exc}")
    st.stop()

# --- History ----------------------------------------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources") or [])

# --- Turn -------------------------------------------------------------------

if user_query := st.chat_input("Ask a legal question..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the law..."):
                answer_text = st.write_stream(
                    stream_answer(agent, user_query, st.session_state.thread_id)
                )
        except Exception as exc:
            st.error(
                "The agent could not complete that request. This is usually an API "
                f"rate limit or a transient network error.\n\n`{type(exc).__name__}: {exc}`"
            )
            st.session_state.messages.pop()  # drop the unanswered user turn
            st.stop()

        sources = retrieved_from_state(agent, st.session_state.thread_id)

        render_sources(sources)

        # Deterministic groundedness check: every Article/Section named in the
        # answer must appear in what was actually retrieved.
        check = verify_citations(answer_text, sources)
        if check["cited"] and not check["verifiable"]:
            st.caption(
                "ℹ️ Citations could not be verified — the retrieved passages carry no "
                "citation metadata. Rebuild the index with `python -m src.ingest`."
            )
        elif check["unsupported"]:
            st.warning(
                "⚠️ This answer cites "
                + ", ".join(check["unsupported"])
                + ", which did not appear in the retrieved passages. Treat it as unverified.",
                icon="⚠️",
            )
        elif check["cited"]:
            st.caption("✅ All citations verified against the retrieved passages.")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": sources}
    )
