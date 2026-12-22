from app.services import tmdb_service


def test_similar_movies_are_parsed(monkeypatch):
    monkeypatch.setattr(
        tmdb_service,
        "tmdb_request",
        lambda *args, **kwargs: {
            "results": [
                {
                    "id": 101,
                    "title": "Example Movie",
                    "overview": "A drama.",
                    "release_date": "2020-01-01",
                    "vote_average": 8.1,
                    "poster_path": "/poster.jpg",
                }
            ]
        },
    )

    result = tmdb_service.get_tmdb_similar_movies(10)

    assert result[0]["tmdb_id"] == 101
    assert result[0]["title"] == "Example Movie"
    assert result[0]["rating"] == 8.1


def test_watch_providers_are_region_specific(monkeypatch):
    monkeypatch.setattr(
        tmdb_service,
        "tmdb_request",
        lambda *args, **kwargs: {
            "results": {
                "IN": {
                    "link": "https://www.themoviedb.org/movie/10/watch",
                    "flatrate": [
                        {
                            "provider_id": 8,
                            "provider_name": "Netflix",
                            "logo_path": "/netflix.png",
                            "display_priority": 1,
                        }
                    ],
                }
            }
        },
    )

    result = tmdb_service.get_tmdb_watch_providers(10, region="IN")

    assert result["region"] == "IN"
    assert result["providers"]["flatrate"][0]["provider_name"] == "Netflix"
    assert result["link"].startswith("https://")


def test_watch_providers_return_none_when_region_unavailable(monkeypatch):
    monkeypatch.setattr(
        tmdb_service,
        "tmdb_request",
        lambda *args, **kwargs: {"results": {}},
    )

    result = tmdb_service.get_tmdb_watch_providers(10, region="IN")

    assert result is None


def test_tmdb_functions_reject_missing_movie_id(monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError("TMDB should not be called without a movie ID.")

    monkeypatch.setattr(tmdb_service, "tmdb_request", unexpected_request)

    assert tmdb_service.get_tmdb_similar_movies(None) == []
    assert tmdb_service.get_tmdb_watch_providers(None, region="IN") is None
