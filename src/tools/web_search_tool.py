"""
Web Search Tool.

Provides a LangChain tool that performs web searches using DuckDuckGo.
Free to use — no API key required.
"""

from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults


_search = DuckDuckGoSearchResults(max_results=5)


@tool
def web_search(query: str) -> str:
    """Search the web for general knowledge about Bangladesh or any topic.

    Use this tool for questions about policies, culture, history, definitions,
    current events, or any general information that is NOT available in the
    institutional, hospital, or restaurant databases. For example:
    - "What is the healthcare policy of Bangladesh?"
    - "What is the role of DGHS in Bangladesh?"
    - "History of education in Bangladesh"

    Args:
        query: A search query string.
    """
    try:
        results = _search.invoke(query)
        return results
    except Exception as e:
        return f"Web search encountered an error: {e}. Please try rephrasing your query."
