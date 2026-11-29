from langchain_core.tools import tool
from langchain_tavily import TavilySearch

from app.core.settings import settings
from app.schemas.search_result import WebSearchResult, CitedWebResult
from app.observability.langfuse import langfuse
from app.agents.collectors.web_search_collector import WebSearchCollector


def create_web_search_tool(
        collector: WebSearchCollector | None = None,
):
    tavily = TavilySearch(
        max_result=5,
        topic="general",
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
    )

    @tool
    async def web_search(query: str) -> list[CitedWebResult]:
        """Search the web for current or external information.

        Use this tool when the user´s question requires information
        that is not available in their stored documents

        Do not use this tool when the answer can be obtained from the
        user's stored documents.

        Use this tool for current information, external research,
        recent events, websites, public information, or topics that
        are not covered by user´s documents.
        """
        with langfuse.start_as_current_observation(
                as_type="retriever",
                name="web_search",
                input={
                    "query": query,
                },
        ) as observation:
            response = await tavily.ainvoke(
                {
                    "query": query,
                }
            )

            web_search_results = [
                WebSearchResult(
                    title=result["title"],
                    url=result["url"],
                    content=result["content"]
                )
                for result in response["results"]
            ]

            if collector is not None:
                collector.add(web_search_results)

            observation.update(
                output={
                    "result_count": len(web_search_results),
                }
            )
            return [
                CitedWebResult(
                    citation_id=(
                        collector.get_citation_id(result.url)
                        if collector is not None
                        else ""
                    ),
                    result=result,
                )
                for result in web_search_results
            ]

    return web_search
