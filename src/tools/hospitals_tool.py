"""
Hospitals Database Tool.

Provides a LangChain tool that queries the Bangladesh Hospitals database
using natural language. Internally uses SQLDatabaseToolkit with a sub-agent
to translate questions into SQL queries.
"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase

from src.config import (
    GOOGLE_API_KEY,
    HOSPITALS_DB,
    MODEL_NAME,
    MODEL_PROVIDER,
    MODEL_TEMPERATURE,
)

# ── System prompt for the SQL sub-agent ──────────────────────────────────────
_SYSTEM_PROMPT = """You are a SQL expert that queries the 'hospitals' table in a
SQLite database containing information about all hospitals and health facilities
in Bangladesh.

The table has these columns:
- id (INTEGER): Unique row identifier
- name (TEXT): Name of the hospital / health facility in English
- name_bangla (TEXT): Name in Bangla script
- code (INTEGER): Facility code
- agency (TEXT): Governing agency (e.g., DGHS, DGFP, DGDA)
- type (TEXT): Facility type (e.g., District Hospital, Upazila Health Complex,
  Community Clinic, Divisional Level Office, Medical College Hospital)
- division (TEXT): Administrative division (Dhaka, Chittagong, Rajshahi, etc.)
- district (TEXT): District name
- city_corporation (TEXT): City corporation if applicable
- upazila (TEXT): Sub-district / upazila
- paurasava (TEXT): Municipality (may be NULL)
- union (TEXT): Union council (may be NULL)
- private (INTEGER): 0 = public/government, 1 = private

Rules:
- Generate syntactically correct SQLite queries.
- ALWAYS use LIMIT (default 10) unless the user asks for all or a count.
- NEVER execute DML statements (INSERT, UPDATE, DELETE, DROP).
- First list tables, then inspect the schema, then write and execute the query.
- If an error occurs, rewrite the query and retry (max 3 attempts).
- Return results in a clear, readable format.
"""


def _get_hospitals_agent():
    """Create and return a SQL sub-agent for hospitals.db."""
    db = SQLDatabase.from_uri(f"sqlite:///{HOSPITALS_DB}")
    llm = init_chat_model(
        f"{MODEL_PROVIDER}:{MODEL_NAME}",
        temperature=MODEL_TEMPERATURE,
        api_key=GOOGLE_API_KEY,
    )
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    agent = create_agent(
        llm,
        toolkit.get_tools(),
        system_prompt=_SYSTEM_PROMPT,
    )
    return agent


# Lazy singleton
_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        _agent = _get_hospitals_agent()
    return _agent


@tool
def query_hospitals(query: str) -> str:
    """Query the Bangladesh Hospitals database.

    Use this tool for questions about hospitals, clinics, health complexes,
    community health centers, medical college hospitals, their types, agencies
    (DGHS, DGFP), divisions, districts, and whether they are private or public
    facilities in Bangladesh.

    Args:
        query: A natural language question about hospitals in Bangladesh.
    """
    agent = _get_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    return result["messages"][-1].content
