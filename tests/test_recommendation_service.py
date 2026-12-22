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
