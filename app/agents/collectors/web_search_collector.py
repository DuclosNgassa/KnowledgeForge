from dataclasses import dataclass, field

from app.schemas.search_result import WebSearchResult, CitedWebResult


@dataclass
class WebSearchCollector:
    results: dict[str, WebSearchResult] = field(default_factory=dict)

    def add(self, results: list[WebSearchResult]) -> None:
        for result in results:
            # Deduplicate repeated URLs across multiple searches.
            self.results[result.url] = result

    def get_results(self) -> list[WebSearchResult]:
        return list(self.results.values())

    def get_citation_id(self, url: str) -> str | None:
        for index, result in enumerate(self.results.values(), start=1):
            if result.url == url:
                return f"W{index}"

        return None

    def get_cited_results(self) -> list[CitedWebResult]:
        return [
            CitedWebResult(
                citation_id=self.get_citation_id(result.url) or "",
                result=result,
            )
            for result in self.get_results()
        ]

    def clear(self):
        self.results.clear()
