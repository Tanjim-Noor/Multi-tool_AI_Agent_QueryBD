"""
Restaurants Database Tool.

Provides a LangChain tool that queries the Bangladesh Restaurant database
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
    MODEL_NAME,
    MODEL_PROVIDER,
    MODEL_TEMPERATURE,
    RESTAURANTS_DB,
)

# ── System prompt for the SQL sub-agent ──────────────────────────────────────
_SYSTEM_PROMPT = """You are a SQL expert that queries the 'restaurants' table in a
SQLite database containing information about restaurants in Bangladesh.

The table has these columns:
- place_id (TEXT): Unique Google Place ID
- name (TEXT): Restaurant name (may include Bangla text)
- latitude (REAL): Latitude coordinate
- longitude (REAL): Longitude coordinate
- rating (REAL): Average rating (0.0 to 5.0, 0.0 may mean unrated)
- number_of_reviews (REAL): Number of customer reviews (may be NULL)
- affluence (REAL): Affluence / price level indicator (may be NULL)
- address (TEXT): Full address string

Rules:
- Generate syntactically correct SQLite queries.
- ALWAYS use LIMIT (default 10) unless the user asks for all or a count.
- NEVER execute DML statements (INSERT, UPDATE, DELETE, DROP).
- First list tables, then inspect the schema, then write and execute the query.
- If an error occurs, rewrite the query and retry (max 3 attempts).
- For location-based queries, use LIKE on the address column.
- When filtering by rating, exclude 0.0-rated entries (likely unrated).
- Return results in a clear, readable format.
"""


def _get_restaurants_agent():
    """Create and return a SQL sub-agent for restaurants.db."""
    db = SQLDatabase.from_uri(f"sqlite:///{RESTAURANTS_DB}")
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
        _agent = _get_restaurants_agent()
    return _agent


@tool
def query_restaurants(query: str) -> str:
    """Query the Bangladesh Restaurant database.

    Use this tool for questions about restaurants in Bangladesh, including their
    names, ratings, number of reviews, affluence/price levels, locations
    (addresses, coordinates), and finding restaurants in specific cities or areas
    like Dhaka, Chattogram, Sylhet, etc.

    Args:
        query: A natural language question about restaurants in Bangladesh.
    """
    agent = _get_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    return result["messages"][-1].content
