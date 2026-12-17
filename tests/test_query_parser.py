import pytest

from app.chatbot import query_parser
from app.emotion.emotion_extractor import get_default_extraction


@pytest.fixture
def local_extraction(monkeypatch):
    """Keep parser tests independent of Gemini API availability."""
    monkeypatch.setattr(
        query_parser,
        "extract_emotion_and_intent",
        lambda **kwargs: get_default_extraction(),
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
