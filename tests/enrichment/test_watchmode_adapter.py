from app.services.enrichment.watchmode_adapter import (
    normalize_watchmode_sources,
)


def test_normalizes_provider_categories():
    sources = [
        {"name": "Netflix", "type": "sub", "region": "IN"},
        {"name": "Amazon Prime", "type": "rent", "region": "IN"},
        {"name": "Apple TV", "type": "buy", "region": "IN"},
        {"name": "YouTube", "type": "free", "region": "IN"},
    ]

    result = normalize_watchmode_sources(sources)

    assert len(result["providers"]["flatrate"]) == 1
    assert len(result["providers"]["rent"]) == 1
    assert len(result["providers"]["buy"]) == 1
    assert len(result["providers"]["free"]) == 1


def test_filters_other_regions():
    sources = [
        {"name": "Netflix", "type": "sub", "region": "IN"},
        {"name": "Hulu", "type": "sub", "region": "US"},
    ]

    result = normalize_watchmode_sources(sources, region="IN")

    providers = result["providers"]["flatrate"]

    assert len(providers) == 1
    assert providers[0]["provider_name"] == "Netflix"


def test_removes_duplicate_providers():
    sources = [
        {"name": "Netflix", "type": "sub", "region": "IN"},
        {"name": "Netflix", "type": "sub", "region": "IN"},
    ]

    result = normalize_watchmode_sources(sources)

    assert len(result["providers"]["flatrate"]) == 1


def test_handles_invalid_input():
    result = normalize_watchmode_sources(None)

    assert result["region"] == "IN"
    assert result["providers"]["flatrate"] == []
