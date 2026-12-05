"""Streamlit chat interface for bundled NYC Taxi analytics."""

import streamlit as st

from src.rag_pipeline import (
    analytics_facts_are_ready,
    answer_from_analytics_facts,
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


st.title("NYC taxi analytics assistant")
st.caption("Ask questions about the cleaned NYC TLC Yellow Taxi data.")

with st.sidebar:
    st.header("Analytics")
    index_ready = analytics_facts_are_ready()
    if index_ready:
        st.badge("Ready", icon=":material/check_circle:", color="green")
        st.caption(
            "Uses the analytics data bundled with this app; no separate API needed."
        )
    else:
        st.badge("Data unavailable", icon=":material/error:", color="red")
        st.error("The bundled analytics facts could not be found.")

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
                result = answer_from_analytics_facts(prompt)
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
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
            st.session_state.setdefault("messages", []).append(
                {"role": "assistant", "content": str(exc), "error": True}
            )
