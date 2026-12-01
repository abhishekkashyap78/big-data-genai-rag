"""Streamlit chat interface for the NYC Taxi analytics RAG API."""

import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from ui.api_client import ApiClientError, ask_api, get_api_health


try:
    API_BASE_URL_FROM_SECRETS = st.secrets.get("API_BASE_URL")
except StreamlitSecretNotFoundError:
    API_BASE_URL_FROM_SECRETS = None

DEFAULT_API_URL = (
    API_BASE_URL_FROM_SECRETS
    or os.getenv("API_BASE_URL")
    or "http://127.0.0.1:8000"
)
SUGGESTED_QUESTIONS = (
    "Which payment type has the highest average fare?",
    "Compare average trip distance by payment type.",
    "How many trips are recorded for each payment type?",
)

st.set_page_config(
    page_title="NYC taxi analytics assistant",
    page_icon=":material/local_taxi:",
    layout="wide",
)


def refresh_api_health(api_url: str) -> None:
    """Fetch and store the API health response for the current browser session."""
    try:
        st.session_state.api_health = get_api_health(api_url)
        st.session_state.api_health_error = None
    except ApiClientError as exc:
        st.session_state.api_health = None
        st.session_state.api_health_error = str(exc)


def refresh_selected_api_health() -> None:
    """Refresh health after the sidebar API URL changes."""
    refresh_api_health(st.session_state.api_base_url)


st.title("NYC taxi analytics assistant")
st.caption("Ask questions about the cleaned NYC TLC Yellow Taxi data.")

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input(
        "API base URL",
        value=DEFAULT_API_URL,
        key="api_base_url",
        on_change=refresh_selected_api_health,
    )
    if "api_health" not in st.session_state:
        refresh_api_health(api_url)
    if st.button("Refresh status", icon=":material/refresh:", width="stretch"):
        refresh_api_health(api_url)

    health = st.session_state.get("api_health")
    health_error = st.session_state.get("api_health_error")
    if health_error:
        st.badge("API offline", icon=":material/error:", color="red")
        st.caption(health_error)
    elif health:
        st.badge("API online", icon=":material/check_circle:", color="green")
        if health["index_ready"]:
            st.badge("RAG index ready", icon=":material/database:", color="green")
        else:
            st.badge("RAG index not built", icon=":material/pending:", color="orange")
            st.info(
                "Build the data layers and vector index before asking questions. "
                "See the project README for the commands."
            )

    st.caption("API: " + api_url.rstrip("/"))

index_ready = bool(
    health
    and health.get("status") == "ok"
    and health.get("index_ready")
)

if not health_error and not index_ready:
    st.info("The API is running, but the RAG index is not ready yet.")
elif health_error:
    st.warning("Start the API, then select **Refresh status** to reconnect.")

suggestions_placeholder = None
suggested_prompt = None
if not st.session_state.get("messages"):
    st.subheader("Try asking")
    if index_ready:
        suggestions_placeholder = st.empty()
        suggested_prompt = suggestions_placeholder.pills(
            "Choose a sample question",
            list(SUGGESTED_QUESTIONS),
            label_visibility="collapsed",
            key="sample_question",
        )
    else:
        for question in SUGGESTED_QUESTIONS:
            st.markdown(f"- {question}")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
            if message.get("confidence") is not None:
                st.caption(f"Retrieval confidence: {message['confidence']:.0%}")
            citations = message.get("citations", [])
            if citations:
                with st.expander(f"Sources ({len(citations)})"):
                    for citation in citations:
                        st.markdown(f"**{citation['id']}**")
                        st.write(citation["text"])

prompt = st.chat_input(
    "Ask about fares, distance, or payment types",
    disabled=not index_ready,
    submit_mode="disable",
)
if suggested_prompt:
    prompt = suggested_prompt

if prompt:
    if suggestions_placeholder:
        suggestions_placeholder.empty()
    st.session_state.setdefault("messages", []).append(
        {"role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/robot:"):
        try:
            with st.spinner("Searching the analytics and preparing an answer..."):
                result = ask_api(api_url, prompt)
            st.markdown(result["answer"])
            st.caption(f"Retrieval confidence: {result['confidence']:.0%}")
            with st.expander(f"Sources ({len(result['citations'])})"):
                for citation in result["citations"]:
                    st.markdown(f"**{citation['id']}**")
                    st.write(citation["text"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result["citations"],
                    "confidence": result["confidence"],
                }
            )
        except ApiClientError as exc:
            st.error(str(exc))
            st.session_state.setdefault("messages", []).append(
                {"role": "assistant", "content": str(exc), "error": True}
            )
