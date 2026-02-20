"""
Institutions Database Tool.

Provides a LangChain tool that queries the Bangladesh Institutional Information
database using natural language. Internally uses SQLDatabaseToolkit with a
sub-agent to translate questions into SQL queries.
"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase

from src.config import (
    GOOGLE_API_KEY,
    INSTITUTIONS_DB,
    MODEL_NAME,
    MODEL_PROVIDER,
    MODEL_TEMPERATURE,
)

# ── System prompt for the SQL sub-agent ──────────────────────────────────────
_SYSTEM_PROMPT = """You are a SQL expert that queries the 'institutions' table in a
SQLite database containing information about educational and government
institutions in Bangladesh.

The table has these columns:
- institute_name (TEXT): Name of the institution
- eiin (INTEGER): Education Institution Identification Number
- institute_type (TEXT): Type (e.g., School, College, Madrasha, University)
- division_id (INTEGER), division (TEXT): Administrative division
- district_id (INTEGER), district (TEXT): District
- thana_id (INTEGER), thana (TEXT): Police station / sub-district
- union_id (INTEGER), union_name (TEXT): Union council
- mauza_id (INTEGER), mauza_name (TEXT): Mauza (locality)
- area_status (TEXT): RURAL or URBAN
- geographical_status (TEXT): Geographic classification
- address (TEXT): Full address
- post (TEXT): Post office
- management_type (TEXT): GOVERNMENT or NON-GOVERNMENT
- mobile (TEXT): Contact number
- student_type (TEXT): Boys / Girls / Co-education
- education_level (TEXT): Education level offered
- affiliation (TEXT): Affiliated board or authority
- mpo_status (TEXT): Monthly Pay Order status (YES/NO)

Rules:
- Generate syntactically correct SQLite queries.
- ALWAYS use LIMIT (default 10) unless the user asks for all or a count.
- NEVER execute DML statements (INSERT, UPDATE, DELETE, DROP).
- First list tables, then inspect the schema, then write and execute the query.
- If an error occurs, rewrite the query and retry (max 3 attempts).
- Return results in a clear, readable format.
"""


def _get_institutions_agent():
    """Create and return a SQL sub-agent for institutions.db."""
    db = SQLDatabase.from_uri(f"sqlite:///{INSTITUTIONS_DB}")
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
        _agent = _get_institutions_agent()
    return _agent


@tool
def query_institutions(query: str) -> str:
    """Query the Bangladesh Institutional Information database.

    Use this tool for questions about universities, colleges, schools, madrasas,
    government institutions, their locations, types, education levels,
    management (government/non-government), and student demographics in Bangladesh.

    Args:
        query: A natural language question about institutions in Bangladesh.
    """
    agent = _get_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    return result["messages"][-1].content
