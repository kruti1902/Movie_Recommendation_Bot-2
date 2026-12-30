"""Standalone experiments combining the three FeelFlix helper modules."""

from app.chatbot.intent_resolution import (
    is_contextual_recommendation_request,
)
from app.chatbot.recommendation_context import (
    resolve_contextual_recommendation_preferences,
)
from app.chatbot.recommendation_quality import (
    evaluate_recommendation_quality,
)


def test_personalised_recommendation_uses_conversation_preferences():
    message = (
        "Based on our conversation, suggest three movies "
        "you think I would enjoy."
    )

    context = {
        "preferences": {
            "genres": ["Drama", "Comedy"],
            "language": ["Hindi"],
            "ending_preference": "happy",
            "story_preferences": ["family", "inspiring"],
        },
        "current_emotions": ["exhausted"],
        "desired_emotions": ["happy", "peaceful"],
    }

    assert is_contextual_recommendation_request(message)

    parsed = resolve_contextual_recommendation_preferences(
        message,
        parsed_query={"requested_count": 3},
        conversation_context=context,
    )

    assert parsed["genres"] == ["Drama", "Comedy"]
    assert parsed["language"] == "Hindi"
    assert parsed["ending_preference"] == "happy"
    assert parsed["story_preferences"] == ["family", "inspiring"]
    assert parsed["desired_emotions"] == ["happy", "peaceful"]
    assert parsed["requested_count"] == 3


def test_new_mood_request_does_not_inherit_old_preferences():
    message = "Suggest romantic comedy movies with happy endings."

    context = {
        "preferences": {
            "genres": ["Thriller"],
            "language": ["Hindi"],
            "intensity": "high",
        },
        "current_emotions": ["stressed"],
    }

    assert not is_contextual_recommendation_request(message)

    parsed = resolve_contextual_recommendation_preferences(
        message,
        parsed_query={"genres": ["Romance", "Comedy"]},
        conversation_context=context,
    )

    assert parsed["genres"] == ["Romance", "Comedy"]
    assert "language" not in parsed
    assert "intensity" not in parsed


def test_ott_question_is_not_a_contextual_recommendation():
    message = "Where can I watch Dangal in India?"

    assert not is_contextual_recommendation_request(message)

    parsed = resolve_contextual_recommendation_preferences(
        message,
        parsed_query={"intent": "general_conversation"},
        conversation_context={
            "preferences": {"genres": ["Comedy"]}
        },
    )

    assert parsed == {"intent": "general_conversation"}


def test_quality_diagnostics_identify_weak_personalised_results():
    recommendations = [
        {
            "title": "Movie A",
            "component_scores": {
                "genre": 0.9,
                "story": 0.2,
                "emotion": 0.3,
            },
        },
        {
            "title": "Movie B",
            "component_scores": {
                "genre": 0.8,
                "story": 0.3,
                "emotion": 0.4,
            },
        },
    ]

    result = evaluate_recommendation_quality(
        recommendations,
        requested_count=3,
        parsed_query={
            "genres": ["Drama"],
            "story_preferences": ["inspiring"],
            "desired_emotions": ["happy"],
        },
    )

    assert result["result_count"] == 2
    assert result["is_complete"] is False
    assert "fewer_results_than_requested" in result["warnings"]
    assert "story" in result["weak_components"]
    assert "emotion" in result["weak_components"]


def test_quality_diagnostics_do_not_modify_recommendations():
    recommendations = [
        {
            "title": "Movie A",
            "score": 0.85,
            "component_scores": {"genre": 0.9},
        }
    ]

    original = [
        {
            "title": "Movie A",
            "score": 0.85,
            "component_scores": {"genre": 0.9},
        }
    ]

    evaluate_recommendation_quality(
        recommendations,
        requested_count=1,
        parsed_query={"genres": ["Comedy"]},
    )

    assert recommendations == original


def test_more_movies_request_does_not_trigger_contextual_recommendation():
    message = "Suggest 10 more movies, but don't repeat earlier recommendations."

    assert not is_contextual_recommendation_request(message)


def test_contextual_request_with_missing_history_is_safe():
    message = "Based on our conversation, suggest movies I might enjoy."

    assert is_contextual_recommendation_request(message)

    parsed = resolve_contextual_recommendation_preferences(
        message,
        parsed_query={"requested_count": 3},
        conversation_context={},
    )

    assert parsed == {"requested_count": 3}


def test_contextual_request_preserves_newly_extracted_preferences():
    message = "Based on our discussion, suggest movies I would enjoy."

    parsed = resolve_contextual_recommendation_preferences(
        message,
        parsed_query={
            "genres": ["Comedy"],
            "language": ["English"],
        },
        conversation_context={
            "preferences": {
                "genres": ["Thriller"],
                "language": ["Hindi"],
                "ending_preference": "happy",
            }
        },
    )

    assert parsed["genres"] == ["Comedy"]
    assert parsed["language"] == ["English"]
    assert parsed["ending_preference"] == "happy"


def test_movie_information_question_does_not_inherit_preferences():
    message = "Tell me everything about Dangal."

    assert not is_contextual_recommendation_request(message)

    parsed = resolve_contextual_recommendation_preferences(
        message,
        parsed_query={"intent": "movie_details"},
        conversation_context={
            "preferences": {"genres": ["Drama"]}
        },
    )

    assert parsed == {"intent": "movie_details"}


def test_quality_diagnostics_handle_missing_component_scores():
    result = evaluate_recommendation_quality(
        [
            {"title": "Movie A"},
            {"title": "Movie B", "component_scores": None},
        ],
        requested_count=2,
        parsed_query={"genres": ["Comedy"]},
    )

    assert result["result_count"] == 2
    assert result["is_complete"] is True
    assert result["average_component_scores"] == {}
    assert result["weak_components"] == []


def test_quality_diagnostics_do_not_flag_high_relevance_results():
    result = evaluate_recommendation_quality(
        [
            {
                "title": "Movie A",
                "emotional_experiences": ["happy"],
                "component_scores": {
                    "genre": 0.9,
                    "story": 0.85,
                    "emotion": 0.8,
                },
            },
            {
                "title": "Movie B",
                "emotional_experiences": ["joyful"],
                "component_scores": {
                    "genre": 0.8,
                    "story": 0.9,
                    "emotion": 0.85,
                },
            },
        ],
        requested_count=2,
        parsed_query={
            "genres": ["Drama"],
            "story_preferences": ["inspiring"],
            "desired_emotions": ["happy"],
        },
    )

    assert result["is_complete"] is True
    assert result["weak_components"] == []
    assert result["warnings"] == []
