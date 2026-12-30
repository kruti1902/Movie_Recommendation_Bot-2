"""Additional regression tests for standalone FeelFlix helpers."""

from app.chatbot.recommendation_context import (
    resolve_contextual_recommendation_preferences,
)
from app.chatbot.recommendation_quality import (
    evaluate_recommendation_quality,
)


def test_contextual_language_matches_production_scalar_format():
    parsed = resolve_contextual_recommendation_preferences(
        "Based on our conversation, suggest movies I would enjoy.",
        parsed_query={},
        conversation_context={
            "preferences": {"language": ["Hindi"]}
        },
    )

    assert parsed["language"] == "Hindi"


def test_high_relevance_with_emotional_metadata_has_no_warning():
    recommendations = [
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
    ]

    result = evaluate_recommendation_quality(
        recommendations,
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


def test_high_scores_without_emotional_metadata_are_still_flagged():
    result = evaluate_recommendation_quality(
        [
            {
                "title": "Movie A",
                "component_scores": {
                    "emotion": 0.9,
                    "genre": 0.9,
                },
            }
        ],
        requested_count=1,
        parsed_query={"desired_emotions": ["happy"]},
    )

    assert "missing_emotional_metadata" in result["warnings"]
