"""
Shared LLM factory.

All tools and the main agent import ``build_llm()`` from here so that
switching the provider in one place (config / Streamlit sidebar) is
automatically reflected everywhere — including the SQL sub-agents inside
each DB tool.

How provider switching works
────────────────────────────
When the Streamlit sidebar (or CLI) calls ``get_agent(provider="ollama")``
it calls ``build_llm("ollama", model)`` with explicit arguments, which
updates the module-level ``_active_provider`` / ``_active_ollama_model``
globals.  All subsequent ``build_llm()`` calls *without* arguments (from
DB tool sub-agents) read those globals, so every component automatically
uses the same provider.
"""

from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama

from src.config import (
    GOOGLE_API_KEY,
    LLM_PROVIDER,
    MODEL_NAME,
    MODEL_PROVIDER,
    MODEL_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

# ── Runtime provider state ────────────────────────────────────────────────────
# These are updated every time build_llm() is called with explicit arguments
# (i.e. when the main agent is (re-)built after a provider switch).
_active_provider: str = LLM_PROVIDER
_active_ollama_model: str = OLLAMA_MODEL


def build_llm(provider: str | None = None, ollama_model: str | None = None):
    """Return a chat-model instance for the requested provider.

    Calling with explicit ``provider`` / ``ollama_model`` also updates the
    shared runtime state so that subsequent zero-argument calls (from DB tool
    sub-agents) automatically use the same provider.

    Args:
        provider:     ``"gemini"`` or ``"ollama"``.  Defaults to the last
                      value set by an explicit call, falling back to
                      ``LLM_PROVIDER`` from config.
        ollama_model: Ollama model tag (e.g. ``"gemma3:4b"``).  Defaults to
                      the last value set by an explicit call, falling back to
                      ``OLLAMA_MODEL`` from config.

    Returns:
        A LangChain ``BaseChatModel`` ready for tool binding / agent use.
    """
    global _active_provider, _active_ollama_model

    # If called with explicit args, update shared state
    if provider is not None:
        _active_provider = provider
    if ollama_model is not None:
        _active_ollama_model = ollama_model

    active_provider = _active_provider
    active_ollama_model = _active_ollama_model

    if active_provider == "ollama":
        return ChatOllama(
            model=active_ollama_model,
            base_url=OLLAMA_BASE_URL,
            temperature=MODEL_TEMPERATURE,
        )

    # Default: Google Gemini
    return init_chat_model(
        f"{MODEL_PROVIDER}:{MODEL_NAME}",
        temperature=MODEL_TEMPERATURE,
        api_key=GOOGLE_API_KEY,
    )
