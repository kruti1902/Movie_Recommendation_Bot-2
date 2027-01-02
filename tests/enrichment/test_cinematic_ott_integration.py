from ui.components.cinematic_ott.integration import build_ott_payload


def test_database_values_take_priority_over_omdb():
    movie = {
        "title": "FeelFlix Movie",
        "overview": "Database synopsis",
        "rating": 8.2,
    }
    enrichment = {
        "omdb": {
            "title": "Different Title",
            "plot": "OMDb synopsis",
            "imdb_rating": "7.5",
        }
    }

    payload, providers = build_ott_payload(movie, enrichment)

    assert payload["title"] == "FeelFlix Movie"
    assert payload["overview"] == "Database synopsis"
    assert payload["rating"] == 8.2
    assert payload["imdb_rating"] == "7.5"
    assert providers == []


def test_youtube_candidate_is_not_marked_official():
    enrichment = {
        "youtube": {
            "url": "https://www.youtube.com/watch?v=abc123",
            "title": "Movie Trailer",
        }
    }

    payload, _ = build_ott_payload({"title": "Movie"}, enrichment)

    assert payload["trailer"]["url"].endswith("abc123")
    assert payload["trailer"]["verified"] is False


def test_musicbrainz_results_remain_unverified():
    enrichment = {
        "musicbrainz": [
            {"title": "Song One", "artists": ["Artist One"]},
        ]
    }

    payload, _ = build_ott_payload({"title": "Movie"}, enrichment)

    assert payload["songs"][0]["title"] == "Song One"
    assert payload["songs"][0]["artist"] == "Artist One"
    assert payload["songs"][0]["verified"] is False


def test_watchmode_categories_are_mapped():
    watchmode = {
        "providers": {
            "flatrate": [
                {"provider_name": "Stream A", "provider_url": "https://a.example"},
            ],
            "rent": [
                {"provider_name": "Rent B", "provider_url": "https://b.example"},
            ],
            "buy": [
                {"provider_name": "Buy C", "provider_url": "https://c.example"},
            ],
            "free": [
                {"provider_name": "Free D", "provider_url": "https://d.example"},
            ],
            "ads": [
                {"provider_name": "Ads E", "provider_url": "https://e.example"},
            ],
        }
    }

    _, providers = build_ott_payload({}, watchmode=watchmode)

    assert [p["type"] for p in providers] == [
        "subscription", "rent", "buy", "free", "ads"
    ]
    assert providers[0]["name"] == "Stream A"


def test_original_movie_is_not_mutated():
    movie = {"title": "Movie"}
    original = movie.copy()

    build_ott_payload(movie, {"musicbrainz": [{"title": "Song"}]})

    assert movie == original
