import pytest
from app.chatbot import chat


def test_empty_database_returns_no_results_without_gemini(monkeypatch):
    monkeypatch.setattr(
        chat,
        "get_recommendations",
        lambda **kwargs: {
            "success": True,
            "recommendations": [],
            "filters_applied": {},
        },
    )

    def unexpected_gemini_call(*args, **kwargs):
        pytest.fail("Gemini must not generate replacement recommendations.")

    monkeypatch.setattr(chat, "generate_response", unexpected_gemini_call)

    result = chat._process_recommendation_request(
        user_message="Suggest an emotional movie",
        parsed_query={},
    )

    assert result["recommendations"] == []
    assert "couldn't find movies" in result["response"].lower()
    assert "database" in result["response"].lower()


def test_database_error_does_not_trigger_gemini(monkeypatch):
    def database_failure(**kwargs):
        raise RuntimeError("Database connection failed")

    def unexpected_gemini_call(prompt):
        pytest.fail("Gemini must not run after a database error.")

    monkeypatch.setattr(chat, "get_recommendations", database_failure)
    monkeypatch.setattr(chat, "generate_response", unexpected_gemini_call)

    with pytest.raises(RuntimeError, match="Database connection failed"):
        chat._process_recommendation_request(
            user_message="Suggest a movie",
            parsed_query={},
        )


def test_existing_database_recommendations_do_not_use_gemini(monkeypatch):
    movie = {"id": 1, "title": "Airlift"}

    monkeypatch.setattr(
        chat,
        "get_recommendations",
        lambda **kwargs: {
            "success": True,
            "recommendations": [movie],
            "filters_applied": {},
        },
    )
    monkeypatch.setattr(
        chat,
        "generate_recommendation_response",
        lambda **kwargs: "Database recommendation: Airlift",
    )

    def unexpected_gemini_call(prompt):
        pytest.fail("Gemini should not replace database recommendations.")

    monkeypatch.setattr(chat, "generate_response", unexpected_gemini_call)

    result = chat._process_recommendation_request(
        user_message="Suggest a movie",
        parsed_query={},
    )

    assert result["recommendations"] == [movie]
    assert "Airlift" in result["response"]


def test_movie_details_use_database_for_gemini_explanation(monkeypatch):
    movie = {
        "title": "Dangal",
        "release_year": 2016,
        "language": "Hindi",
        "rating": 8.3,
    }

    monkeypatch.setattr(
        chat,
        "_get_movie_details",
        lambda title: movie,
    )

    captured = {}

    def fake_gemini_response(prompt):
        captured["prompt"] = prompt
        return "Dangal is a Hindi sports drama released in 2016."

    monkeypatch.setattr(
        chat,
        "generate_response",
        fake_gemini_response,
    )

    result = chat.process_chat_message(
        user_message="Tell me about Dangal",
    )

    assert result["success"] is True
    assert result["movie_result"] == movie
    assert "Dangal" in result["response"]
    assert "2016" in result["response"]
    assert "Dangal" in captured["prompt"]
    assert "Hindi" in captured["prompt"]
    assert "8.3" in captured["prompt"]
