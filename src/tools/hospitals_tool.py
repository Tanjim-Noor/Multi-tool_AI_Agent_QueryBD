"""
Hospitals Database Tool.

Provides a LangChain tool that queries the Bangladesh Hospitals database
using natural language. Internally uses SQLDatabaseToolkit with a sub-agent
to translate questions into SQL queries.
"""

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase

from src.config import HOSPITALS_DB
from src.llm import build_llm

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


def _make_hospitals_agent():
    """Create a fresh SQL sub-agent for hospitals.db using the active provider."""
    db = SQLDatabase.from_uri(f"sqlite:///{HOSPITALS_DB}")
    llm = build_llm()
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    return create_agent(
        llm,
        toolkit.get_tools(),
        system_prompt=_SYSTEM_PROMPT,
    )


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
    agent = _make_hospitals_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    return result["messages"][-1].content
