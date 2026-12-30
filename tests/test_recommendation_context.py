from copy import deepcopy

import pytest

from app.chatbot.recommendation_context import (
    resolve_contextual_recommendation_preferences,
)


REQUEST = "Based on our conversation, suggest three movies I would enjoy."


def test_reuses_previous_preferences():
    context = {
        "preferences": {
            "genres": ["Drama"],
            "language": "Hindi",
            "min_rating": 7,
        },
        "desired_emotions": ["inspired"],
        "desired_experiences": ["heartwarming"],
    }
    result = resolve_contextual_recommendation_preferences(
        REQUEST, {"intent": "general_conversation", "genres": []}, context
    )
    assert result["genres"] == ["Drama"]
    assert result["language"] == "Hindi"
    assert result["min_rating"] == 7
    assert result["desired_emotions"] == ["inspired"]
    assert result["desired_experiences"] == ["heartwarming"]


def test_current_preferences_take_precedence():
    context = {"preferences": {"genres": ["Drama"], "language": "Hindi"}}
    result = resolve_contextual_recommendation_preferences(
        REQUEST, {"genres": ["Comedy"], "language": "English"}, context
    )
    assert result["genres"] == ["Comedy"]
    assert result["language"] == "English"


def test_non_contextual_request_does_not_inherit_history():
    result = resolve_contextual_recommendation_preferences(
        "Suggest romantic comedy movies.",
        {"genres": ["Romance", "Comedy"]},
        {"preferences": {"language": "Hindi", "min_rating": 8}},
    )
    assert result == {"genres": ["Romance", "Comedy"]}


def test_requested_count_is_not_overwritten():
    result = resolve_contextual_recommendation_preferences(
        REQUEST,
        {"requested_count": 3},
        {"preferences": {"genres": ["Drama"]}, "requested_count": 10},
    )
    assert result["requested_count"] == 3


def test_inputs_are_not_mutated():
    query = {"genres": [], "requested_count": 3}
    context = {"preferences": {"genres": ["Drama"]}}
    query_before, context_before = deepcopy(query), deepcopy(context)
    resolve_contextual_recommendation_preferences(REQUEST, query, context)
    assert query == query_before
    assert context == context_before


@pytest.mark.parametrize("context", [None, {}, {"preferences": None}, "invalid"])
def test_invalid_context_is_safe(context):
    query = {"requested_count": 3}
    result = resolve_contextual_recommendation_preferences(
        REQUEST, query, context
    )
    assert result == query
    assert result is not query


def test_normalizes_single_language_from_context():
    result = resolve_contextual_recommendation_preferences(
        REQUEST,
        {"genres": []},
        {"preferences": {"language": ["Hindi"]}},
    )
    assert result["language"] == "Hindi"


def test_preserves_multiple_languages_from_context():
    result = resolve_contextual_recommendation_preferences(
        REQUEST,
        {"genres": []},
        {"preferences": {"language": ["Hindi", "English"]}},
    )
    assert result["language"] == ["Hindi", "English"]


def test_recovers_legacy_top_level_emotions():
    context = {
        "preferences": {"genres": ["Drama"]},
        "current_emotion": "stressed",
        "desired_emotions": ["peaceful"],
    }
    result = resolve_contextual_recommendation_preferences(
        REQUEST, {}, context
    )
    assert result["current_emotion"] == "stressed"
    assert result["desired_emotions"] == ["peaceful"]


def test_empty_history_does_not_overwrite_parsed_preferences():
    result = resolve_contextual_recommendation_preferences(
        REQUEST,
        {"genres": ["Comedy"], "language": "Hindi"},
        {"preferences": {"genres": [], "language": ""}},
    )
    assert result["genres"] == ["Comedy"]
    assert result["language"] == "Hindi"
