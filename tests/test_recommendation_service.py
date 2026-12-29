from app.services import recommendation_service as service

from app.services.recommendation_service import (
    prepare_ranked_recommendations,
    get_applied_preferences,
)


def ranked(movie, score):
    return {
        "movie": movie,
        "score": score,
        "component_scores": {},
    }


def test_removes_exact_duplicate_records_and_keeps_highest_ranked():
    movies = [
        ranked({
            "id": 1,
            "title": "Bajirao Mastani",
            "release_year": 2015,
            "language": "hi",
        }, 0.95),
        ranked({
            "id": 2,
            "title": "BAJIRAO-MASTANI",
            "release_year": 2015,
            "language": "Hindi",
        }, 0.80),
    ]

    result = prepare_ranked_recommendations(movies)

    assert len(result) == 1
    assert result[0]["id"] == 1


def test_preserves_different_known_release_years():
    movies = [
        ranked({
            "id": 1,
            "title": "The Movie",
            "release_year": 2000,
            "language": "en",
        }, 0.95),
        ranked({
            "id": 2,
            "title": "The Movie",
            "release_year": 2020,
            "language": "en",
        }, 0.90),
    ]

    result = prepare_ranked_recommendations(movies)

    assert len(result) == 2


def test_preserves_different_languages():
    movies = [
        ranked({
            "id": 1,
            "title": "The Movie",
            "release_year": None,
            "language": "en",
            "overview": "A detective investigates a mysterious disappearance.",
            "runtime": 108,
        }, 0.95),
        ranked({
            "id": 2,
            "title": "The Movie",
            "release_year": None,
            "language": "fr",
            "overview": "A detective investigates a mysterious disappearance.",
            "runtime": 108,
        }, 0.90),
    ]

    result = prepare_ranked_recommendations(movies)

    assert len(result) == 2


def test_removes_missing_year_duplicate_with_matching_plot():
    overview = (
        "When an executive of the BLU Corporation mysteriously "
        "vanishes in Mortem, New Mexico, a private detective and "
        "washed-up war veteran team up to find him, yet the man "
        "they hunt is more dangerous than they can possibly imagine."
    )

    movies = [
        ranked({
            "id": 1,
            "title": "Emesis Blue",
            "release_year": 2023,
            "language": "en",
            "overview": overview,
            "runtime": 108,
        }, 0.96),
        ranked({
            "id": 2,
            "title": "EMESIS BLUE",
            "release_year": None,
            "language": "English",
            "overview": overview,
            "runtime": 109,
        }, 0.90),
    ]

    result = prepare_ranked_recommendations(movies)

    assert len(result) == 1
    assert result[0]["id"] == 1


def test_preserves_similar_title_with_different_plot():
    movies = [
        ranked({
            "id": 1,
            "title": "The Movie",
            "release_year": 2020,
            "language": "en",
            "overview": "A detective investigates a mysterious disappearance.",
            "runtime": 108,
        }, 0.95),
        ranked({
            "id": 2,
            "title": "The Movie",
            "release_year": None,
            "language": "en",
            "overview": "A family travels across the country to rebuild their lives.",
            "runtime": 108,
        }, 0.90),
    ]

    result = prepare_ranked_recommendations(movies)

    assert len(result) == 2

def test_result_limit_does_not_count_unreturned_movies_as_duplicates(caplog):
    import logging

    movies = [
        ranked({
            "id": movie_id,
            "title": f"Unique Movie {movie_id}",
            "release_year": 2000 + movie_id,
            "language": "en",
        }, 0.99 - movie_id / 100)
        for movie_id in range(1, 6)
    ]

    with caplog.at_level(logging.INFO):
        result = prepare_ranked_recommendations(movies, limit=2)

    assert len(result) == 2
    assert "Removed 3 duplicate ranked movie records." not in caplog.text
    assert "Removed 0 duplicate ranked movie records." not in caplog.text



def test_applied_preferences_include_duration_preference():
    preferences = get_applied_preferences({
        "duration_preference": "short",
        "max_runtime": 120,
    })

    assert preferences["duration_preference"] == "short"
    assert preferences["max_runtime"] == 120


def test_get_recommendations_runs_pipeline_in_correct_order(monkeypatch):
    retrieved = [
        {"id": 1, "title": "Movie A"},
        {"id": 2, "title": "Movie B"},
        {"id": 3, "title": "Movie C"},
    ]
    filtered = [
        {"id": 2, "title": "Movie B"},
        {"id": 3, "title": "Movie C"},
    ]
    ranked_movies = [
        ranked({"id": 3, "title": "Movie C"}, 0.95),
        ranked({"id": 2, "title": "Movie B"}, 0.85),
    ]
    calls = []

    def fake_retrieve(**kwargs):
        calls.append("retrieve")
        assert kwargs["user_query"] == "comforting Hindi movies"
        assert kwargs["parsed_query"] == {"language": "Hindi"}
        assert kwargs["limit"] == 40
        assert kwargs["exclude_movie_ids"] == [1]
        assert kwargs["exclude_movie_titles"] == ["Movie A"]
        return retrieved

    def fake_filter(**kwargs):
        calls.append("filter")
        assert kwargs["movies"] == [
            {"id": 2, "title": "Movie B"},
            {"id": 3, "title": "Movie C"},
        ]
        assert kwargs["parsed_query"] == {"language": "Hindi"}
        return filtered

    def fake_rank(**kwargs):
        calls.append("rank")
        assert kwargs["movies"] == filtered
        assert kwargs["parsed_query"] == {"language": "Hindi"}
        assert kwargs["top_k"] == 2
        return ranked_movies

    monkeypatch.setattr(service, "retrieve_movies_for_query", fake_retrieve)
    monkeypatch.setattr(service, "apply_movie_filters", fake_filter)
    monkeypatch.setattr(service, "rank_movies", fake_rank)

    result = service.get_recommendations(
        user_query="  comforting Hindi movies  ",
        parsed_query={"language": "Hindi"},
        limit=2,
        retrieval_limit=40,
        exclude_movie_ids=[1],
        exclude_movie_titles=["Movie A"],
    )

    assert calls == ["retrieve", "filter", "rank"]
    assert result["success"] is True
    assert result["total_retrieved"] == 3
    assert result["total_filtered"] == 2
    assert result["total_recommended"] == 2
    assert [movie["id"] for movie in result["recommendations"]] == [3, 2]


def test_get_recommendations_excludes_previously_shown_movies_before_filtering(
    monkeypatch,
):
    retrieved = [
        {"id": 1, "title": "Already Shown"},
        {"id": 2, "title": "New Movie"},
    ]
    captured = {}

    monkeypatch.setattr(
        service,
        "retrieve_movies_for_query",
        lambda **kwargs: retrieved,
    )

    def fake_filter(**kwargs):
        captured["movies"] = kwargs["movies"]
        return kwargs["movies"]

    monkeypatch.setattr(service, "apply_movie_filters", fake_filter)
    monkeypatch.setattr(
        service,
        "rank_movies",
        lambda **kwargs: [ranked(movie, 0.9) for movie in kwargs["movies"]],
    )

    result = service.get_recommendations(
        user_query="recommend something",
        exclude_movie_ids=[1],
    )

    assert captured["movies"] == [{"id": 2, "title": "New Movie"}]
    assert [movie["id"] for movie in result["recommendations"]] == [2]
    assert result["total_retrieved"] == 2


def test_get_recommendations_stops_when_retrieval_is_empty(monkeypatch):
    calls = []

    monkeypatch.setattr(
        service,
        "retrieve_movies_for_query",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        service,
        "apply_movie_filters",
        lambda **kwargs: calls.append("filter") or [],
    )
    monkeypatch.setattr(
        service,
        "rank_movies",
        lambda **kwargs: calls.append("rank") or [],
    )

    result = service.get_recommendations(
        user_query="comforting movies",
    )

    assert result["success"] is True
    assert result["total_retrieved"] == 0
    assert result["total_filtered"] == 0
    assert result["recommendations"] == []
    assert calls == []


def test_get_recommendations_stops_when_filtering_removes_all_movies(
    monkeypatch,
):
    calls = []

    monkeypatch.setattr(
        service,
        "retrieve_movies_for_query",
        lambda **kwargs: [{"id": 1, "title": "Movie A"}],
    )
    monkeypatch.setattr(
        service,
        "apply_movie_filters",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        service,
        "rank_movies",
        lambda **kwargs: calls.append("rank") or [],
    )

    result = service.get_recommendations(
        user_query="Hindi comedy movies",
        parsed_query={"language": "Hindi", "genres": ["Comedy"]},
    )

    assert result["success"] is True
    assert result["total_retrieved"] == 1
    assert result["total_filtered"] == 0
    assert result["recommendations"] == []
    assert calls == []
