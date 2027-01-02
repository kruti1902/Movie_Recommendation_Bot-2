from ui.components.cinematic_ott import page_integration as page


def test_ott_page_uses_existing_enrichment_once(monkeypatch):
    calls = []

    monkeypatch.setattr(
        page,
        "get_optional_cinematic_enrichment",
        lambda movie: calls.append("enrichment") or {
            "omdb": {"imdb_rating": "8.1"},
            "youtube": None,
            "musicbrainz": [],
        },
    )

    monkeypatch.delenv("WATCHMODE_API_KEY", raising=False)

    rendered = {}

    monkeypatch.setattr(
        page,
        "render_ott_movie_page",
        lambda movie, providers=None: rendered.update({
            "movie": movie,
            "providers": providers,
        }),
    )

    page.display_feelflix_ott_page({"title": "Test Movie"})

    assert calls == ["enrichment"]
    assert rendered["movie"]["imdb_rating"] == "8.1"
    assert rendered["providers"] == []


def test_watchmode_is_mapped_into_ott_providers(monkeypatch):
    monkeypatch.setenv("WATCHMODE_API_KEY", "test-key")

    monkeypatch.setattr(
        page,
        "get_optional_cinematic_enrichment",
        lambda movie: {},
    )

    monkeypatch.setattr(
        page,
        "find_watchmode_title",
        lambda **kwargs: {"watchmode_id": 123},
    )

    monkeypatch.setattr(
        page,
        "get_streaming_sources",
        lambda **kwargs: [{
            "name": "Test Stream",
            "type": "sub",
            "region": "IN",
            "web_url": "https://example.com/watch",
        }],
    )

    monkeypatch.setattr(
        page,
        "normalize_watchmode_sources",
        lambda sources, region: {
            "region": region,
            "providers": {
                "flatrate": [{
                    "provider_name": "Test Stream",
                    "provider_url": "https://example.com/watch",
                }]
            },
        },
    )

    rendered = {}

    monkeypatch.setattr(
        page,
        "render_ott_movie_page",
        lambda movie, providers=None: rendered.update({
            "movie": movie,
            "providers": providers,
        }),
    )

    page.display_feelflix_ott_page({
        "title": "Test Movie",
        "release_year": 2020,
    })

    assert rendered["providers"][0]["type"] == "subscription"
    assert rendered["providers"][0]["name"] == "Test Stream"


def test_watchmode_failure_does_not_block_ott_page(monkeypatch):
    monkeypatch.setenv("WATCHMODE_API_KEY", "test-key")

    monkeypatch.setattr(
        page,
        "get_optional_cinematic_enrichment",
        lambda movie: {},
    )

    def fail_lookup(**kwargs):
        raise RuntimeError("Watchmode unavailable")

    monkeypatch.setattr(page, "find_watchmode_title", fail_lookup)

    rendered = {}

    monkeypatch.setattr(
        page,
        "render_ott_movie_page",
        lambda movie, providers=None: rendered.update({
            "movie": movie,
            "providers": providers,
        }),
    )

    page.display_feelflix_ott_page({"title": "Test Movie"})

    assert rendered["movie"]["title"] == "Test Movie"
    assert rendered["providers"] == []


def test_invalid_movie_is_rejected():
    try:
        page.display_feelflix_ott_page(None)
    except ValueError as error:
        assert "selected movie" in str(error)
    else:
        raise AssertionError("Invalid movie should be rejected")
