import pytest

from app.chatbot import query_parser
from app.emotion.emotion_extractor import (
    extract_emotion_locally,
    get_default_extraction,
)


@pytest.fixture
def local_extraction(monkeypatch):
    """Keep parser tests independent of Gemini API availability."""
    monkeypatch.setattr(
        query_parser,
        "extract_emotion_and_intent",
        lambda **kwargs: extract_emotion_locally(**kwargs),
    )


def test_empty_query_raises_value_error(local_extraction):
    with pytest.raises(ValueError):
        query_parser.parse_user_query("")


def test_happy_alone_requires_clarification(local_extraction):
    result = query_parser.parse_user_query("Happy")

    assert result["needs_clarification"] is True
    assert "movie titled" in result["clarification_question"]
    assert "feel happy" in result["clarification_question"]


def test_uplifting_request_detects_emotional_experience(local_extraction):
    result = query_parser.parse_user_query(
        "I feel sad and want something uplifting"
    )

    assert "sadness" in result["current_emotions"]
    assert "feel_good" in result["desired_experiences"]
    assert "happiness" in result["desired_emotions"]


def test_explicit_hindi_language_is_detected(local_extraction):
    result = query_parser.parse_user_query(
        "Recommend a Hindi movie"
    )

    assert result["language"] == "Hindi"


def test_explicit_english_language_is_detected(local_extraction):
    result = query_parser.parse_user_query(
        "Recommend an English movie"
    )

    assert result["language"] == "English"


def test_romantic_request_preserves_romance_preferences(local_extraction):
    result = query_parser.parse_user_query(
        "Recommend a cute romantic movie"
    )

    assert (
        "cute_romance" in result["desired_experiences"]
        or "love" in result["desired_emotions"]
    )


def test_happy_ending_preference_is_preserved(local_extraction):
    result = query_parser.parse_user_query(
        "Recommend a romantic movie with a happy ending"
    )

    assert result["ending_preference"] == "happy"


def test_movie_details_intent_is_preserved(monkeypatch):
    extraction = get_default_extraction()
    extraction.update({
        "intent": "movie_details",
        "movie_title_query": "Airlift",
    })

    monkeypatch.setattr(
        query_parser,
        "extract_emotion_and_intent",
        lambda **kwargs: extraction.copy(),
    )

    result = query_parser.parse_user_query("Tell me about Airlift")

    assert result["intent"] == "movie_details"
    assert result["movie_title_query"] == "Airlift"


def test_action_genre_with_current_sadness_does_not_imply_mood_change(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Suggest an action movie for when I feel sad"
    )

    assert "Action" in result["genres"]
    assert "sadness" in result["current_emotions"]
    assert result["emotion_direction"] in ("EXPLORE", None)


def test_romance_genre_and_happiness_experience_are_preserved(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Recommend a romantic movie that makes me happy"
    )

    assert "Romance" in result["genres"]
    assert (
        "feel_good" in result["desired_experiences"]
        or "happiness" in result["desired_emotions"]
    )


def test_horror_genre_does_not_automatically_mean_desired_fear(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Recommend a horror movie with a happy ending"
    )

    assert "Horror" in result["genres"]
    assert result["ending_preference"] == "happy"
    assert "fear" not in result["desired_emotions"]


def test_thriller_genre_and_explicit_excitement_are_preserved(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Suggest a thriller that makes me feel excited"
    )

    assert "Thriller" in result["genres"]
    assert "excitement" in result["desired_emotions"]


def test_bad_day_comedy_preserves_mood_transformation(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "I want a comedy to forget my bad day"
    )

    assert "Comedy" in result["genres"]
    assert result["emotion_direction"] in ("ESCAPE", "CHANGE")
    assert result["intent"] == "mood_transformation"


def test_complex_romance_query_extracts_all_filters(local_extraction):
    result = query_parser.parse_user_query(
        "Suggest 10 romantic English movies released between 2010 and 2020, "
        "rated above 7.5, with a runtime under 120 minutes."
    )

    assert "Romance" in result["genres"]
    assert result["language"] == "English"
    assert result["min_year"] == 2010
    assert result["max_year"] == 2020
    assert result["min_rating"] == pytest.approx(7.500001)
    assert result["max_rating"] is None
    assert result["max_runtime"] == 120
    assert result["requested_count"] == 10


def test_lonely_comforting_hindi_query_extracts_all_preferences(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "I feel lonely. Recommend comforting Hindi movies with emotional "
        "stories, happy endings, low intensity, and no horror or violence."
    )

    assert "loneliness" in result["current_emotions"]
    assert result["language"] == "Hindi"
    assert "comforting" in result["desired_experiences"]
    assert result["ending_preference"] == "happy"
    assert result["is_happy_ending"] is True
    assert result["intensity"] == 1
    assert "horror" in result["avoid"]
    assert "violence" in result["avoid"]


def test_thriller_query_extracts_year_rating_ending_and_avoidance(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Find 5 thriller movies released after 2020 with unexpected endings, "
        "IMDb rating above 7, and no excessive violence."
    )

    assert "Thriller" in result["genres"]
    assert result["min_year"] == 2021
    assert "mind_bending" in result["desired_experiences"]
    assert result["min_rating"] == pytest.approx(7.000001)
    assert result["requested_count"] == 5
    assert "violence" in result["avoid"]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Show movies rated above 8", {"min_rating": 8.000001}),
        ("Show movies rated below 6", {"max_rating": 5.999999}),
        ("Show movies rated between 6 and 8", {
            "min_rating": 6,
            "max_rating": 8,
        }),
        ("Show movies under 90 minutes", {"max_runtime": 90}),
        ("Show movies over 120 minutes", {"min_runtime": 120}),
        ("Show movies between 90 and 120 minutes", {
            "min_runtime": 90,
            "max_runtime": 120,
        }),
        ("Show movies released since 2018", {"min_year": 2018}),
        ("Show movies released before 2010", {"max_year": 2009}),
        ("Show movies released in 2022", {"release_year": 2022}),
    ],
)
def test_structured_numeric_filters(local_extraction, query, expected):
    result = query_parser.parse_user_query(query)

    for key, value in expected.items():
        assert result[key] == pytest.approx(value)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Show PG-13 movies", "PG-13"),
        ("Show U rated movies", "U"),
        ("Show R rated movies", "R"),
    ],
)
def test_content_rating_extraction(local_extraction, query, expected):
    result = query_parser.parse_user_query(query)
    assert result["content_rating"] == expected


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Show movies on Netflix", "Netflix"),
        ("Show movies on Prime Video", "Prime Video"),
        ("Show movies on Hulu", "Hulu"),
    ],
)
def test_streaming_provider_extraction(local_extraction, query, expected):
    result = query_parser.parse_user_query(query)
    assert expected in result["streaming_providers"]


def test_comforting_ending_preference_is_preserved(local_extraction):
    result = query_parser.parse_user_query(
        "I feel sad. Recommend a Hindi movie with a comforting ending"
    )

    assert result["ending_preference"] == "happy"
    assert result["is_happy_ending"] is True

def test_sharing_current_emotion_does_not_trigger_recommendation(local_extraction):
    result = query_parser.parse_user_query("I feel sad")

    assert result["intent"] == "general_conversation"
    assert "sadness" in result["current_emotions"]


def test_wanting_uplifting_feeling_without_movie_request_is_not_recommendation(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "I feel sad and want something uplifting"
    )

    assert result["intent"] == "general_conversation"
    assert "feel_good" in result["desired_experiences"]


def test_casual_genre_preference_does_not_trigger_recommendation(
    local_extraction,
):
    result = query_parser.parse_user_query("I like comedy movies")

    assert result["intent"] == "general_conversation"
    assert "Comedy" in result["genres"]


def test_movie_search_with_language_and_year_is_preserved(local_extraction):
    result = query_parser.parse_user_query("Hindi movies after 2020")

    assert result["language"] == "Hindi"
    assert result["min_year"] == 2021
    assert result["intent"] == "movie_search"


def test_want_a_movie_with_desired_emotion_triggers_recommendation(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "I want a movie that makes me happy"
    )

    assert result["intent"] in (
        "emotion_based_recommendation",
        "mood_transformation",
    )

def test_explicit_movie_recommendation_still_triggers_recommendation(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Recommend a comedy movie"
    )

    assert result["intent"] in (
        "genre_based_recommendation",
        "mood_transformation",
    )


def test_general_conversation_intent_overrides_inherited_emotion_request_type():
    result = query_parser.determine_request_type(
        intent="general_conversation",
        classification={"request_type": "emotion_based"},
        extracted_data={
            "desired_emotions": ["happiness"],
            "desired_experiences": ["comforting"],
        },
    )

    assert result == "general"


@pytest.mark.parametrize(
    "query",
    [
        "Suggest 5 lighthearted comedy movies",
        "Suggest 5 light-hearted comedy movies",
    ],
)
def test_lighthearted_comedy_detects_canonical_story_preference(
    local_extraction, query
):
    result = query_parser.parse_user_query(query)

    assert result["story_preferences"] == ["light_hearted"]


def test_dark_comedy_detects_story_preference(local_extraction):
    result = query_parser.parse_user_query(
        "Suggest 5 dark comedy movies"
    )

    assert "dark_comedy" in result["story_preferences"]


def test_feel_good_comedy_does_not_force_lighthearted_story_preference(
    local_extraction,
):
    result = query_parser.parse_user_query(
        "Suggest 5 feel-good comedy movies"
    )

    assert result["story_preferences"] == []
    assert "feel_good" in result["desired_experiences"]
