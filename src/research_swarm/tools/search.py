import logging
import os

from autogen_core.tools import FunctionTool

logger = logging.getLogger(__name__)


async def web_search(query: str, num_results: int = 5) -> str:
    """Search the web for up-to-date information on any topic."""
    serper_key = os.getenv("SERPER_API_KEY", "")
    if not serper_key:
        return (
            f"[Search unavailable — SERPER_API_KEY not set]\n"
            f"Provide information about: {query}"
        )

    try:
        from langchain_community.utilities import GoogleSerperAPIWrapper

        search = GoogleSerperAPIWrapper(serper_api_key=serper_key, k=num_results)
        return search.run(query)
    except Exception as exc:
        logger.warning("Serper search failed for query '%s': %s", query, exc)
        return f"Search failed: {exc}"


def get_search_tools() -> list[FunctionTool]:
    """Return the standard web-search tool for use in researcher agents."""
    return [
        FunctionTool(
            web_search,
            description=(
                "Search the web for up-to-date information on any topic. "
                "Use this to gather facts, statistics, news, and expert opinions."
            ),
        )
    ]


async def get_mcp_tools() -> list:
    """Return MCP fetch tools if available (Linux / WSL recommended)."""
    try:
        from autogen_ext.tools.mcp import StdioMcpToolAdapter, StdioServerParams

        params = StdioServerParams(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-fetch"],
        )
        adapter = StdioMcpToolAdapter(server_params=params)
        await adapter.start()
        logger.info("MCP fetch tools loaded (%d tools)", len(adapter.tools))
        return list(adapter.tools)
    except Exception as exc:
        logger.warning("MCP tools unavailable (%s). Falling back to Serper.", exc)
        return []
