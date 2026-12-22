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


def _movie_reference_context():
    from app.chatbot.conversation_context import (
        create_conversation_context,
        update_recommendation_history,
    )

    context = create_conversation_context()
    movies = [
        {"id": 1, "title": "Dangal", "release_year": 2016},
        {"id": 2, "title": "Airlift", "release_year": 2016},
        {"id": 3, "title": "3 Idiots", "release_year": 2009},
    ]

    return update_recommendation_history(
        context,
        movie_ids=[1, 2, 3],
        movie_titles=["Dangal", "Airlift", "3 Idiots"],
        movies=movies,
    )


def test_resolve_second_recommended_movie():
    context = _movie_reference_context()

    result = chat._resolve_movie_reference(
        "Tell me about the second one",
        context,
    )

    assert result == "Airlift"
    assert context["selected_movie"]["id"] == 2


def test_resolve_last_recommended_movie():
    context = _movie_reference_context()

    result = chat._resolve_movie_reference(
        "Tell me about the last movie",
        context,
    )

    assert result == "3 Idiots"
    assert context["selected_movie"]["id"] == 3


def test_resolve_pronoun_using_selected_movie():
    context = _movie_reference_context()

    from app.chatbot.conversation_context import select_recommended_movie
    select_recommended_movie(context, position=2)

    result = chat._resolve_movie_reference(
        "Tell me its story",
        context,
    )

    assert result == "Airlift"


def test_resolve_director_follow_up_reference():
    context = _movie_reference_context()

    from app.chatbot.conversation_context import select_recommended_movie
    select_recommended_movie(context, position=1)

    result = chat._resolve_movie_reference(
        "Who directed it?",
        context,
    )

    assert result == "Dangal"


def test_invalid_position_does_not_select_a_movie():
    context = _movie_reference_context()

    result = chat._resolve_movie_reference(
        "Tell me about the tenth one",
        context,
    )

    assert result is None
    assert context["selected_movie"] is None


def test_complete_multiturn_movie_conversation(monkeypatch):
    movies = [
        {
            "id": 101,
            "title": "Airlift",
            "release_year": 2016,
            "language": "Hindi",
            "rating": 7.9,
        },
        {
            "id": 102,
            "title": "Dangal",
            "release_year": 2016,
            "language": "Hindi",
            "rating": 8.3,
        },
    ]

    monkeypatch.setattr(
        chat,
        "parse_user_query",
        lambda *args, **kwargs: {"intent": "recommendation"},
    )

    monkeypatch.setattr(
        chat,
        "_merge_selected_filters",
        lambda parsed_query, **kwargs: parsed_query,
    )

    monkeypatch.setattr(
        chat,
        "_is_movie_search_request",
        lambda message: False,
    )

    monkeypatch.setattr(
        chat,
        "_needs_clarification",
        lambda parsed_query: False,
    )

    monkeypatch.setattr(
        chat,
        "_should_generate_recommendations",
        lambda parsed_query: True,
    )

    monkeypatch.setattr(
        chat,
        "get_recommendations",
        lambda **kwargs: {
            "success": True,
            "recommendations": movies,
            "filters_applied": {},
        },
    )

    monkeypatch.setattr(
        chat,
        "generate_recommendation_response",
        lambda **kwargs: "Here are two movies: Airlift and Dangal.",
    )

    detail_calls = []

    def fake_movie_details(title):
        detail_calls.append(title)
        return {
            "title": "Dangal",
            "release_year": 2016,
            "language": "Hindi",
            "rating": 8.3,
        }

    monkeypatch.setattr(
        chat,
        "_get_movie_details",
        fake_movie_details,
    )

    explanation_calls = []

    def fake_movie_explanation(
        user_message,
        requested_title,
        movie,
    ):
        explanation_calls.append(
            {
                "user_message": user_message,
                "requested_title": requested_title,
                "movie": movie,
            }
        )
        return f"Answer about {requested_title}."

    monkeypatch.setattr(
        chat,
        "_generate_gemini_movie_explanation",
        fake_movie_explanation,
    )

    # Turn 1: Get recommendations.
    first = chat.process_chat_message(
        "Suggest romantic movies"
    )

    assert first["success"] is True
    assert [m["title"] for m in first["recommendations"]] == [
        "Airlift",
        "Dangal",
    ]

    context = first["conversation_context"]

    assert len(context["last_recommendation_movies"]) == 2

    # Turn 2: Ask about the second recommendation.
    second = chat.process_chat_message(
        "Tell me about the second one",
        conversation_context=context,
    )

    assert second["success"] is True
    assert detail_calls[-1] == "Dangal"
    assert second["conversation_context"]["selected_movie"]["title"] == "Dangal"

    # Turn 3: Use a pronoun to refer to the same movie.
    third = chat.process_chat_message(
        "Who directed it?",
        conversation_context=second["conversation_context"],
    )

    assert third["success"] is True
    assert detail_calls[-1] == "Dangal"

    assert [call["requested_title"] for call in explanation_calls] == [
        "Dangal",
        "Dangal",
    ]

    history = third["conversation_context"]["conversation_history"]

    assert any(
        item.get("message") == "Tell me about the second one"
        for item in history
    )

    assert any(
        item.get("message") == "Who directed it?"
        for item in history
    )
