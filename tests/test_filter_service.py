
import pytest

from app.services.filter_service import apply_movie_filters


@pytest.fixture
def movies():
    return [
        {
            "id": 1,
            "title": "Zindagi Na Milegi Dobara",
            "release_year": 2011,
            "language": "Hindi",
            "genres": ["Drama", "Comedy", "Adventure"],
            "runtime": 153,
            "rating": 8.2,
            "ending_type": "happy",
            "is_happy_ending": True,
            "emotional_experiences": ["feel_good", "friendship", "inspiring"],
            "primary_emotions": ["happiness", "joy"],
            "streaming_providers": ["Netflix"],
            "overview": "Three friends travel together and discover life.",
        },
        {
            "id": 2,
            "title": "Aashiqui 2",
            "release_year": 2013,
            "language": "Hindi",
            "genres": ["Romance", "Drama"],
            "runtime": 132,
            "rating": 7.0,
            "ending_type": "tragic",
            "is_happy_ending": False,
            "emotional_experiences": ["heartbreaking", "romantic"],
            "primary_emotions": ["sadness", "love"],
            "streaming_providers": ["Amazon Prime Video"],
            "overview": "An emotional romantic story.",
        },
        {
            "id": 3,
            "title": "The Dark Knight",
            "release_year": 2008,
            "language": "English",
            "genres": ["Action", "Crime", "Drama"],
            "runtime": 152,
            "rating": 9.0,
            "ending_type": "bittersweet",
            "is_happy_ending": False,
            "emotional_experiences": ["intense", "thrilling"],
            "primary_emotions": ["fear", "excitement"],
            "streaming_providers": ["Netflix"],
            "overview": "A superhero faces a dangerous criminal.",
        },
    ]


def get_titles(result):
    return [movie["title"] for movie in result]


def test_no_filters_returns_all_movies(movies):
    result = apply_movie_filters(movies, {})
    assert len(result) == 3


def test_language_filter(movies):
    result = apply_movie_filters(movies, {"language": "Hindi"})
    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "Aashiqui 2",
    ]


def test_genre_filter(movies):
    result = apply_movie_filters(movies, {"genres": ["Romance"]})
    assert get_titles(result) == ["Aashiqui 2"]


def test_year_range_filter(movies):
    result = apply_movie_filters(
        movies,
        {"year_from": 2010, "year_to": 2015},
    )
    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "Aashiqui 2",
    ]


def test_minimum_year_filter(movies):
    result = apply_movie_filters(movies, {"year_from": 2012})
    assert get_titles(result) == ["Aashiqui 2"]


def test_maximum_runtime_filter(movies):
    result = apply_movie_filters(movies, {"max_runtime": 140})
    assert get_titles(result) == ["Aashiqui 2"]


def test_minimum_rating_filter(movies):
    result = apply_movie_filters(movies, {"min_rating": 8.0})
    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "The Dark Knight",
    ]


def test_happy_ending_filter(movies):
    result = apply_movie_filters(movies, {"happy_ending": True})
    assert get_titles(result) == ["Zindagi Na Milegi Dobara"]


def test_ending_preference_filter(movies):
    result = apply_movie_filters(movies, {"ending_preference": "tragic"})
    assert get_titles(result) == ["Aashiqui 2"]



def test_happy_ending_keeps_movies_with_unknown_ending_metadata(movies):
    movies.append({
        "id": 4,
        "title": "Unknown Ending Film",
        "genres": ["Romance"],
        "ending_type": None,
        "is_happy_ending": None,
    })

    result = apply_movie_filters(
        movies,
        {"ending_preference": "happy"},
    )

    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "Unknown Ending Film",
    ]


def test_streaming_provider_filter(movies):
    result = apply_movie_filters(
        movies,
        {"streaming_providers": ["Netflix"]},
    )
    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "The Dark Knight",
    ]


def test_desired_experience_filter(movies):
    result = apply_movie_filters(
        movies,
        {"desired_experiences": ["heartbreaking"]},
    )
    assert get_titles(result) == ["Aashiqui 2"]


def test_desired_emotion_filter(movies):
    result = apply_movie_filters(
        movies,
        {"desired_emotions": ["sadness"]},
    )
    assert get_titles(result) == ["Aashiqui 2"]


def test_avoid_horror_does_not_remove_unrelated_movies(movies):
    result = apply_movie_filters(movies, {"avoid": ["horror"]})
    assert len(result) == 3


def test_avoid_action_removes_matching_movie(movies):
    result = apply_movie_filters(movies, {"avoid": ["action"]})
    assert "The Dark Knight" not in get_titles(result)


def test_filters_can_be_combined(movies):
    result = apply_movie_filters(
        movies,
        {
            "language": "Hindi",
            "genres": ["Drama"],
            "min_rating": 7.5,
            "happy_ending": True,
        },
    )
    assert get_titles(result) == ["Zindagi Na Milegi Dobara"]


def test_empty_movie_list():
    assert apply_movie_filters([], {"language": "Hindi"}) == []


def test_short_duration_preference(movies):
    movies.append({
        "id": 4,
        "title": "Short Film",
        "runtime": 95,
    })

    result = apply_movie_filters(
        movies,
        {"duration_preference": "short"},
    )

    assert get_titles(result) == ["Short Film"]


def test_long_duration_preference(movies):
    result = apply_movie_filters(
        movies,
        {"duration_preference": "long"},
    )

    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "The Dark Knight",
    ]


def test_explicit_runtime_limit_overrides_duration_preference(movies):
    result = apply_movie_filters(
        movies,
        {
            "duration_preference": "short",
            "max_runtime": 140,
        },
    )

    assert get_titles(result) == ["Aashiqui 2"]
