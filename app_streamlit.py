"""
Streamlit Web Chat Interface.

Provides a web-based chat UI for interacting with the Multi-Tool
AI Agent for Bangladesh.

Usage:
    streamlit run app_streamlit.py
"""

import streamlit as st

from src.agent import get_agent

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bangladesh AI Agent",
    page_icon="🇧🇩",
    layout="centered",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🇧🇩 Bangladesh AI Agent")
    st.markdown("---")
    st.markdown(
        """
        **Multi-Tool AI Agent** that can answer questions about Bangladesh using:
        
        - 📚 **Institutions DB** — Universities, colleges, schools, madrasas
        - 🏥 **Hospitals DB** — Hospitals, clinics, health facilities
        - 🍽️ **Restaurants DB** — Restaurant ratings, locations
        - 🌐 **Web Search** — General knowledge, policies, history
        """
    )
    st.markdown("---")
    st.markdown("### 💡 Example Queries")
    example_queries = [
        "List top 10 hospitals in Dhaka.",
        "Which universities offer medical degrees?",
        "Find restaurants in Chattogram.",
        "What is the healthcare policy of Bangladesh?",
        "How many government institutions are in Rajshahi?",
    ]
    for q in example_queries:
        if st.button(q, key=f"example_{q}", use_container_width=True):
            st.session_state["example_query"] = q

    st.markdown("---")
    st.markdown(
        """
        **Tech Stack:** LangChain · Google Gemini · SQLite · DuckDuckGo  
        **Data:** HuggingFace Datasets
        """
    )

# ── Session State ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent" not in st.session_state:
    with st.spinner("Initializing AI Agent..."):
        try:
            st.session_state.agent = get_agent()
        except Exception as e:
            st.error(f"Failed to initialize agent: {e}")
            st.info("Make sure GOOGLE_API_KEY is set in your .env file.")
            st.stop()

# ── Chat Header ──────────────────────────────────────────────────────────────
st.title("🇧🇩 Multi-Tool AI Agent for Bangladesh")
st.caption("Ask me about institutions, hospitals, restaurants, or general knowledge about Bangladesh!")

# ── Display Chat History ─────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── Handle Example Query from Sidebar ────────────────────────────────────────
if "example_query" in st.session_state:
    prompt = st.session_state.pop("example_query")
else:
    prompt = st.chat_input("Ask a question about Bangladesh...")

# ── Process User Input ───────────────────────────────────────────────────────
if prompt:
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                agent = st.session_state.agent
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": prompt}]}
                )
                response = result["messages"][-1].content
                st.markdown(response)
            except Exception as e:
                response = f"Sorry, I encountered an error: {e}. Please try again."
                st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
