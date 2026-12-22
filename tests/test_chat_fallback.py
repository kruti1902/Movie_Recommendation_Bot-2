import pytest
from app.chatbot import chat


def test_empty_database_uses_gemini_fallback(monkeypatch):
    monkeypatch.setattr(
        chat,
        "get_recommendations",
        lambda **kwargs: {
            "success": True,
            "recommendations": [],
            "filters_applied": {},
        },
    )
    monkeypatch.setattr(
        chat,
        "generate_response",
        lambda prompt: "AI suggestion: Taare Zameen Par",
    )

    result = chat._process_recommendation_request(
        user_message="Suggest an emotional movie",
        parsed_query={},
    )

    assert "AI-generated suggestions" in result["response"]
    assert "Taare Zameen Par" in result["response"]
    assert result["recommendations"] == []


def test_hard_filters_prevent_gemini_fallback(monkeypatch):
    def unexpected_gemini_call(prompt):
        pytest.fail("Gemini must not bypass active hard filters.")

    monkeypatch.setattr(chat, "generate_response", unexpected_gemini_call)

    response = chat._generate_gemini_recommendation_fallback(
        user_message="Suggest a Hindi comedy",
        parsed_query={},
        applied_preferences={"language": "Hindi"},
    )

    assert "haven't bypassed" in response
    assert "relax" in response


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


def test_movie_details_use_database_not_gemini(monkeypatch):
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

    def unexpected_gemini_call(*args, **kwargs):
        pytest.fail("Gemini must not generate database movie details.")

    monkeypatch.setattr(
        chat,
        "generate_response",
        unexpected_gemini_call,
    )

    result = chat.process_chat_message(
        user_message="Tell me about Dangal",
    )

    assert result["success"] is True
    assert result["movie_result"] == movie
    assert "Dangal" in result["response"]
    assert "2016" in result["response"]
    assert "Hindi" in result["response"]


def test_parsed_query_hard_filters_prevent_gemini_fallback(monkeypatch):
    def unexpected_gemini_call(prompt):
        pytest.fail("Gemini must not bypass parsed query filters.")

    monkeypatch.setattr(chat, "generate_response", unexpected_gemini_call)

    response = chat._generate_gemini_recommendation_fallback(
        user_message="Suggest Hindi movies",
        parsed_query={"language": "Hindi"},
        applied_preferences={},
    )

    assert "haven't bypassed" in response


def test_default_any_ending_does_not_block_gemini_fallback(monkeypatch):
    monkeypatch.setattr(
        chat,
        "generate_response",
        lambda prompt: "AI suggestion: Dangal",
    )

    response = chat._generate_gemini_recommendation_fallback(
        user_message="Suggest an emotional movie",
        parsed_query={"ending_preference": "any"},
        applied_preferences={},
    )

    assert "AI-generated suggestions" in response
    assert "Dangal" in response



def test_duration_preference_prevents_gemini_fallback(monkeypatch):
    def unexpected_gemini_call(prompt):
        pytest.fail('Gemini must not bypass duration preferences.')

    monkeypatch.setattr(chat, 'generate_response', unexpected_gemini_call)

    response = chat._generate_gemini_recommendation_fallback(
        user_message='Suggest a short movie',
        parsed_query={'duration_preference': 'short'},
        applied_preferences={},
    )

    assert 'haven' in response
