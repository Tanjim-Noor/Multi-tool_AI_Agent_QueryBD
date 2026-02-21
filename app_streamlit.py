"""
Streamlit Web Chat Interface.

Provides a web-based chat UI for interacting with the Multi-Tool
AI Agent for Bangladesh.

Usage:
    streamlit run app_streamlit.py
"""

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from src.agent import get_agent
from src.config import LLM_PROVIDER, OLLAMA_MODEL

# ── Tool Display Metadata ────────────────────────────────────────────────────
TOOL_META = {
    "query_institutions": {
        "icon": "📚",
        "label": "Institutions Database",
        "color": "blue",
    },
    "query_hospitals": {
        "icon": "🏥",
        "label": "Hospitals Database",
        "color": "red",
    },
    "query_restaurants": {
        "icon": "🍽️",
        "label": "Restaurants Database",
        "color": "orange",
    },
    "web_search": {
        "icon": "🌐",
        "label": "Web Search (DuckDuckGo)",
        "color": "green",
    },
}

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
        **Multi-Tool AI Agent** that answers questions about Bangladesh using:

        - 📚 **Institutions DB** — Universities, colleges, schools, madrasas
        - 🏥 **Hospitals DB** — Hospitals, clinics, health facilities
        - 🍽️ **Restaurants DB** — Restaurant ratings, locations
        - 🌐 **Web Search** — General knowledge, policies, history
        """
    )
    st.markdown("---")

    # ── LLM Provider Switcher ─────────────────────────────────────────────────
    st.markdown("### 🤖 LLM Provider")
    provider_choice = st.radio(
        "Select provider",
        options=["gemini", "ollama"],
        index=0 if LLM_PROVIDER == "gemini" else 1,
        format_func=lambda p: "☁️  Google Gemini" if p == "gemini" else "🦙  Ollama (local)",
        label_visibility="collapsed",
    )

    ollama_model_input = OLLAMA_MODEL  # default from config
    if provider_choice == "gemini":
        st.caption("Uses `gemini-2.5-flash-lite` via Google AI. Requires `GOOGLE_API_KEY` in `.env`.")
    else:
        ollama_model_input = st.text_input(
            "Ollama model tag",
            value=OLLAMA_MODEL,
            placeholder="e.g. qwen2.5:7b, llama3.2:3b",
            help="Any model tag pulled via `ollama pull <model>`.",
        )
        st.caption("Runs locally at `http://localhost:11434`. No API key needed.")
        st.warning(
            "⚠️ **Tool calling required.** Not all Ollama models support tools. "
            "Recommended: `qwen2.5:7b`, `qwen2.5:3b`, `qwen3:4b`, `llama3.2:3b`, `llama3.1:8b`, `mistral:7b`.  \n"
            "Models that **do NOT** work: `gemma3:*`, `gemma2:*`.",
            icon=None,
        )

    # Re-initialize agent when provider or model changes
    prev_provider = st.session_state.get("_provider")
    prev_ollama_model = st.session_state.get("_ollama_model")
    if provider_choice != prev_provider or ollama_model_input != prev_ollama_model:
        st.session_state["_provider"] = provider_choice
        st.session_state["_ollama_model"] = ollama_model_input
        # Clear existing agent so it gets rebuilt below
        st.session_state.pop("agent", None)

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
        **Tech Stack:** LangChain · Gemini / Ollama · SQLite · DuckDuckGo
        **Data:** HuggingFace Datasets
        """
    )

# ── Session State ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent" not in st.session_state:
    _label = (
        f"Initializing Gemini agent (`gemini-2.5-flash-lite`)..."
        if provider_choice == "gemini"
        else f"Initializing Ollama agent (`{ollama_model_input}`)..."
    )
    with st.spinner(_label):
        try:
            st.session_state.agent = get_agent(
                provider=provider_choice,
                ollama_model=ollama_model_input,
            )
        except Exception as e:
            st.error(f"Failed to initialize agent: {e}")
            if provider_choice == "gemini":
                st.info("Make sure `GOOGLE_API_KEY` is set in your `.env` file.")
            else:
                st.info(
                    f"Make sure Ollama is running (`ollama serve`) "
                    f"and the model is pulled (`ollama pull {ollama_model_input}`)."
                )
            st.stop()

# ── Chat Header ──────────────────────────────────────────────────────────────
st.title("🇧🇩 Multi-Tool AI Agent for Bangladesh")
_active_model = (
    "gemini-2.5-flash-lite (Google Gemini)"
    if provider_choice == "gemini"
    else f"{ollama_model_input} (Ollama local)"
)
st.caption(
    f"Active model: **{_active_model}** — "
    "Ask about institutions, hospitals, restaurants, or general knowledge about Bangladesh!"
)

# ── Display Chat History ─────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        # Show tool call badge if present
        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                meta = TOOL_META.get(tc["name"], {"icon": "🔧", "label": tc["name"]})
                st.markdown(
                    f":{meta['color']}[{meta['icon']} **Tool called:** {meta['label']}]"
                    f"  \n`Query: {tc['args']}`"
                )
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

    # Get agent response with tool tracking
    with st.chat_message("assistant"):
        tool_calls_made = []
        final_response = ""

        try:
            agent = st.session_state.agent

            # Use st.status to show live tool-call tracking while the agent runs
            with st.status("🤔 Agent thinking...", expanded=True) as status:
                for chunk in agent.stream(
                    {"messages": [{"role": "user", "content": prompt}]},
                    stream_mode="updates",
                ):
                    for step, data in chunk.items():
                        msg = data["messages"][-1]

                        # ── Model decided to call a tool ─────────────────────
                        if (
                            step == "model"
                            and isinstance(msg, AIMessage)
                            and msg.tool_calls
                        ):
                            for tc in msg.tool_calls:
                                meta = TOOL_META.get(
                                    tc["name"],
                                    {"icon": "🔧", "label": tc["name"], "color": "gray"},
                                )
                                query_arg = tc.get("args", {}).get("query", "")
                                st.write(
                                    f"{meta['icon']} **Tool:** `{meta['label']}`  \n"
                                    f"📝 **Query sent:** `{query_arg}`"
                                )
                                tool_calls_made.append(
                                    {"name": tc["name"], "args": query_arg}
                                )

                        # ── Tool returned a result ────────────────────────────
                        elif step == "tools" and isinstance(msg, ToolMessage):
                            meta = TOOL_META.get(
                                msg.name,
                                {"icon": "🔧", "label": msg.name, "color": "gray"},
                            )
                            preview = str(msg.content)[:200].replace("\n", " ")
                            st.write(
                                f"✅ **{meta['label']} responded** "
                                f"*(preview: {preview}...)*"
                            )

                        # ── Final model response (no tool calls) ─────────────
                        elif (
                            step == "model"
                            and isinstance(msg, AIMessage)
                            and not msg.tool_calls
                            and msg.content
                        ):
                            final_response = msg.content

                # Update status label to summarize tools used
                if tool_calls_made:
                    labels = ", ".join(
                        TOOL_META.get(t["name"], {"label": t["name"]})["label"]
                        for t in tool_calls_made
                    )
                    status.update(
                        label=f"✅ Done — used: {labels}",
                        state="complete",
                        expanded=False,
                    )
                else:
                    status.update(
                        label="✅ Done",
                        state="complete",
                        expanded=False,
                    )

            # Display the final answer
            if final_response:
                st.markdown(final_response)
            else:
                final_response = "Sorry, I could not generate a response. Please try again."
                st.warning(final_response)

        except Exception as e:
            final_response = f"Error: {e}"
            st.error(final_response)

    # Save to chat history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_response,
            "tool_calls": tool_calls_made,
        }
    )
