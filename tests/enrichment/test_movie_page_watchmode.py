from ui.components.cinematic import movie_page


def mock_streamlit(monkeypatch):
    calls = []

    for method in (
        "subheader",
        "caption",
        "markdown",
        "info",
        "write",
        "link_button",
    ):
        monkeypatch.setattr(
            movie_page.st,
            method,
            lambda *args, _method=method, **kwargs:
                calls.append((_method, args, kwargs)),
        )

    return calls


def test_watchmode_displays_verified_provider(monkeypatch):
    calls = mock_streamlit(monkeypatch)
    monkeypatch.setenv("WATCHMODE_API_KEY", "test-key")

    monkeypatch.setattr(
        movie_page,
        "find_watchmode_title",
        lambda **kwargs: {
            "watchmode_id": 123,
            "title": "Test Movie",
            "year": 2020,
        },
    )

    monkeypatch.setattr(
        movie_page,
        "get_streaming_sources",
        lambda **kwargs: [{
            "name": "Test Provider",
            "type": "sub",
            "region": "IN",
            "web_url": "https://example.com/movie",
        }],
    )

    movie_page.display_optional_watchmode_availability({
        "title": "Test Movie",
        "release_year": 2020,
        "tmdb_id": 456,
    })

    assert any(
        call[0] == "link_button"
        and call[1][0] == "Open Test Provider"
        for call in calls
    )


def test_watchmode_handles_unmatched_movie(monkeypatch):
    calls = mock_streamlit(monkeypatch)
    monkeypatch.setenv("WATCHMODE_API_KEY", "test-key")

    monkeypatch.setattr(
        movie_page,
        "find_watchmode_title",
        lambda **kwargs: None,
    )

    movie_page.display_optional_watchmode_availability({
        "title": "Unknown Movie",
    })

    assert any(
        call[0] == "info"
        and "could not verify" in call[1][0]
        for call in calls
    )


def test_watchmode_skips_when_api_key_missing(monkeypatch):
    calls = mock_streamlit(monkeypatch)
    monkeypatch.delenv("WATCHMODE_API_KEY", raising=False)

    def unexpected_call(**kwargs):
        raise AssertionError("Watchmode matching should not run")

    monkeypatch.setattr(
        movie_page,
        "find_watchmode_title",
        unexpected_call,
    )

    movie_page.display_optional_watchmode_availability({
        "title": "Test Movie",
    })

    assert calls == []


def test_watchmode_handles_empty_provider_results(monkeypatch):
    calls = mock_streamlit(monkeypatch)
    monkeypatch.setenv("WATCHMODE_API_KEY", "test-key")

    monkeypatch.setattr(
        movie_page,
        "find_watchmode_title",
        lambda **kwargs: {"watchmode_id": 123, "title": "Test Movie"},
    )

    monkeypatch.setattr(
        movie_page,
        "get_streaming_sources",
        lambda **kwargs: [],
    )

    movie_page.display_optional_watchmode_availability({
        "title": "Test Movie",
    })

    assert any(
        call[0] == "info"
        and "No streaming providers" in call[1][0]
        for call in calls
    )
