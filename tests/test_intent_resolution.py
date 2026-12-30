import pytest

from app.chatbot.intent_resolution import (
    is_contextual_recommendation_request,
)


@pytest.mark.parametrize(
    "message",
    [
        "Based on our conversation, suggest three movies you think I would enjoy.",
        "Based on what we discussed, recommend movies for me.",
        "From our conversation, pick five movies I would like.",
        "Considering our discussion, show me movies I might enjoy.",
        "Based on my preferences, suggest some movies.",
        "You think I would enjoy these kinds of movies, recommend some.",
    ],
)
def test_detects_contextual_recommendation_requests(message):
    assert is_contextual_recommendation_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "Hello, how are you?",
        "Tell me about Dangal.",
        "Where can I watch Dangal?",
        "Suggest romantic comedy movies.",
        "I enjoyed our conversation.",
        "",
        None,
        123,
    ],
)
def test_rejects_non_contextual_or_non_recommendation_requests(message):
    assert is_contextual_recommendation_request(message) is False


@pytest.mark.parametrize(
    "message",
    [
        "Give me more like these.",
        "What should I watch based on my taste?",
        "Pick something I would enjoy.",
        "Considering everything we discussed, what would you recommend?",
        "Suggest three movies similar to the ones we discussed.",
    ],
)
def test_detects_natural_contextual_recommendation_requests(message):
    assert is_contextual_recommendation_request(message) is True
