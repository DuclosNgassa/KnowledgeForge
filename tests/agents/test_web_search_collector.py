from app.agents.collectors.web_search_collector import WebSearchCollector
from app.schemas.search_result import WebSearchResult


def create_result(url: str) -> WebSearchResult:
    return WebSearchResult(
        title=f"Result for {url}",
        url=url,
        content=f"Content from {url}",
    )


def test_add_results_assigns_stable_citation_ids():
    collector = WebSearchCollector()

    result_1 = create_result("https://example.com/1")
    result_2 = create_result("https://example.com/2")

    collector.add([result_1, result_2])

    assert collector.get_citation_id(result_1.url) == "W1"
    assert collector.get_citation_id(result_2.url) == "W2"


def test_add_results_deduplicates_by_url():
    collector = WebSearchCollector()

    result = create_result("https://example.com")

    collector.add([result])
    collector.add([result])

    assert len(collector.get_results()) == 1
    assert collector.get_citation_id(result.url) == "W1"


def test_get_cited_results_preserves_citation_ids():
    collector = WebSearchCollector()

    result_1 = create_result("https://example.com/1")
    result_2 = create_result("https://example.com/2")

    collector.add([result_1, result_2])

    cited_results = collector.get_cited_results()

    assert len(cited_results) == 2
    assert cited_results[0].citation_id == "W1"
    assert cited_results[0].result == result_1
    assert cited_results[1].citation_id == "W2"
    assert cited_results[1].result == result_2


def test_clear_resets_results_and_citation_ids():
    collector = WebSearchCollector()

    collector.add([create_result("https://example.com/1")])
    collector.clear()

    assert collector.get_results() == []
    assert collector.get_citation_id("https://example.com/1") is None

    collector.add([create_result("https://example.com/2")])

    assert collector.get_citation_id("https://example.com/2") == "W1"
