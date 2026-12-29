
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



def test_happy_ending_excludes_movies_with_unknown_ending_metadata(movies):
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

    assert get_titles(result) == ["Zindagi Na Milegi Dobara"]


def test_happy_ending_boolean_excludes_unknown_metadata(movies):
    movies.append({
        "id": 4,
        "title": "Unknown Ending Film",
        "genres": ["Romance"],
        "ending_type": None,
        "is_happy_ending": None,
    })

    result = apply_movie_filters(
        movies,
        {"is_happy_ending": True},
    )

    assert get_titles(result) == ["Zindagi Na Milegi Dobara"]


def test_ordinary_search_keeps_unknown_ending_metadata(movies):
    movies.append({
        "id": 4,
        "title": "Unknown Ending Film",
        "genres": ["Romance"],
        "ending_type": None,
        "is_happy_ending": None,
    })

    result = apply_movie_filters(movies, {})

    assert "Unknown Ending Film" in get_titles(result)


def test_streaming_provider_filter(movies):
    result = apply_movie_filters(
        movies,
        {"streaming_providers": ["Netflix"]},
    )
    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "The Dark Knight",
    ]


def test_desired_experience_does_not_hard_filter_candidates(movies):
    result = apply_movie_filters(
        movies,
        {"desired_experiences": ["heartbreaking"]},
    )
    assert len(result) == 3


def test_desired_emotion_does_not_hard_filter_candidates(movies):
    result = apply_movie_filters(
        movies,
        {"desired_emotions": ["sadness"]},
    )
    assert len(result) == 3


def test_avoid_horror_does_not_remove_unrelated_movies(movies):
    result = apply_movie_filters(movies, {"avoid": ["horror"]})
    assert len(result) == 3


def test_avoid_action_removes_matching_movie(movies):
    result = apply_movie_filters(movies, {"avoid": ["action"]})
    assert "The Dark Knight" not in get_titles(result)


def test_avoid_heartbreaking_excludes_matching_experience(movies):
    result = apply_movie_filters(movies, {"avoid": ["heartbreaking"]})
    assert "Aashiqui 2" not in get_titles(result)
    assert "Zindagi Na Milegi Dobara" in get_titles(result)


def test_avoid_sadness_excludes_matching_emotion(movies):
    result = apply_movie_filters(movies, {"avoid": ["sadness"]})
    assert "Aashiqui 2" not in get_titles(result)


def test_avoid_sad_ending_excludes_tragic_movies(movies):
    result = apply_movie_filters(movies, {"avoid": ["sad ending"]})
    assert "Aashiqui 2" not in get_titles(result)



def test_avoid_horror_excludes_horror_genre():
    movies = [
        {"id": 1, "title": "Horror Film", "genres": ["Horror"]},
        {"id": 2, "title": "Comedy Film", "genres": ["Comedy"]},
        {"id": 3, "title": "Unknown Genre Film", "genres": None},
    ]

    result = apply_movie_filters(movies, {"avoid": ["horror"]})

    assert get_titles(result) == ["Comedy Film", "Unknown Genre Film"]


def test_avoid_action_uses_genre_metadata():
    movies = [
        {"id": 1, "title": "Action Film", "genres": ["Action"]},
        {"id": 2, "title": "Drama Film", "genres": ["Drama"]},
    ]

    result = apply_movie_filters(movies, {"avoid": ["action"]})

    assert get_titles(result) == ["Drama Film"]


def test_avoid_tragic_stories_checks_ending_metadata():
    movies = [
        {"id": 1, "title": "Tragic Film", "ending_type": "tragic"},
        {"id": 2, "title": "Happy Film", "ending_type": "happy"},
        {"id": 3, "title": "Unknown Film", "ending_type": None},
    ]

    result = apply_movie_filters(movies, {"avoid": ["tragic stories"]})

    assert get_titles(result) == ["Happy Film", "Unknown Film"]


def test_avoid_depressing_checks_emotional_metadata():
    movies = [
        {
            "id": 1,
            "title": "Sad Film",
            "primary_emotions": ["sadness"],
        },
        {
            "id": 2,
            "title": "Happy Film",
            "primary_emotions": ["happiness"],
        },
    ]

    result = apply_movie_filters(movies, {"avoid": ["depressing"]})

    assert get_titles(result) == ["Happy Film"]


def test_avoid_filter_does_not_reject_missing_metadata():
    movies = [
        {"id": 1, "title": "Unclassified Film"},
    ]

    result = apply_movie_filters(movies, {"avoid": ["horror"]})

    assert get_titles(result) == ["Unclassified Film"]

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


def test_avoid_text_matching_uses_word_boundaries():
    movies = [
        {"id": 1, "title": "Warm Family",
         "overview": "A warm family comedy about friendship."},
        {"id": 2, "title": "War Story",
         "overview": "A story about war and its consequences."},
    ]

    result = apply_movie_filters(movies, {"avoid": ["war"]})

    assert get_titles(result) == ["Warm Family"]


def test_avoid_text_matching_still_matches_complete_phrases():
    movies = [
        {"id": 1, "title": "Quiet Journey",
         "overview": "A family discovers a new beginning."},
        {"id": 2, "title": "War Story",
         "overview": "A story about the horrors of war."},
    ]

    result = apply_movie_filters(movies, {"avoid": ["horrors of war"]})

    assert get_titles(result) == ["Quiet Journey"]



def test_positive_ending_filter_excludes_bittersweet_and_unknown(movies):
    movies.extend([
        {
            "id": 4,
            "title": "Hopeful Film",
            "ending_type": "hopeful",
            "is_happy_ending": True,
        },
        {
            "id": 5,
            "title": "Unknown Ending Film",
            "ending_type": None,
            "is_happy_ending": None,
        },
    ])

    result = apply_movie_filters(
        movies,
        {"ending_preference": "happy"},
    )

    assert get_titles(result) == [
        "Zindagi Na Milegi Dobara",
        "Hopeful Film",
    ]


def test_comforting_experience_still_excludes_horror():
    movies = [
        {"id": 1, "title": "Horror Film", "genres": ["Horror"]},
        {"id": 2, "title": "Drama Film", "genres": ["Drama"]},
    ]

    result = apply_movie_filters(
        movies,
        {"desired_experiences": ["comforting"]},
    )

    assert get_titles(result) == ["Drama Film"]

def make_reviewed_safety_status(status):
    metadata = {
        "status": status,
        "source": "Verified content review",
        "review_method": "human_review",
        "reviewer": "reviewer_1",
        "reviewed_at": "2026-12-28T10:00:00Z",
    }

    if status == "present":
        metadata["evidence"] = "Violence is depicted."

    return metadata


def test_strict_safety_allows_reviewed_absent_categories(movies):
    for movie in movies:
        movie["content_safety_metadata"] = {
            "violence": make_reviewed_safety_status("reviewed_absent"),
            "abuse": make_reviewed_safety_status("reviewed_absent"),
        }

    result = apply_movie_filters(
        movies,
        {"content_safety": {"strict": True, "exclude": ["violence", "abuse"]}},
    )
    assert len(result) == 3


def test_strict_safety_excludes_present_category(movies):
    for movie in movies:
        movie["content_safety_metadata"] = {
            "violence": make_reviewed_safety_status("reviewed_absent"),
            "abuse": make_reviewed_safety_status("reviewed_absent"),
        }

    movies[0]["content_safety_metadata"]["violence"] = (
        make_reviewed_safety_status("present")
    )

    result = apply_movie_filters(
        movies,
        {"content_safety": {"strict": True, "exclude": ["violence", "abuse"]}},
    )
    assert len(result) == 2
    assert "Zindagi Na Milegi Dobara" not in get_titles(result)


def test_strict_safety_excludes_unknown_category(movies):
    for movie in movies:
        movie["content_safety_metadata"] = {
            "violence": make_reviewed_safety_status("unknown"),
        }

    result = apply_movie_filters(
        movies,
        {"content_safety": {"strict": True, "exclude": ["violence"]}},
    )
    assert result == []


def test_strict_safety_excludes_missing_category(movies):
    for movie in movies:
        movie["content_safety_metadata"] = {
            "violence": make_reviewed_safety_status("reviewed_absent"),
        }

    movies[0]["content_safety_metadata"].pop("violence")

    result = apply_movie_filters(
        movies,
        {"content_safety": {"strict": True, "exclude": ["violence"]}},
    )
    assert len(result) == 2
    assert "Zindagi Na Milegi Dobara" not in get_titles(result)


def test_strict_safety_excludes_invalid_review_metadata(movies):
    for movie in movies:
        movie["content_safety_metadata"] = {
            "violence": {
                "status": "reviewed_absent",
                "source": "Verified content review",
            }
        }

    result = apply_movie_filters(
        movies,
        {"content_safety": {"strict": True, "exclude": ["violence"]}},
    )
    assert result == []


def test_non_strict_safety_does_not_change_existing_filtering(movies):
    result = apply_movie_filters(
        movies,
        {"content_safety": {"strict": False, "exclude": ["violence"]}},
    )
    assert len(result) == 3

def test_strict_safety_rejects_empty_exclusions():
    from app.services.filter_service import matches_content_safety

    movie = {"content_safety_metadata": {}}
    assert matches_content_safety(movie, {"strict": True, "exclude": []}) is False
