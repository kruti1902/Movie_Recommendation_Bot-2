import pytest
from app.chatbot import chat


def test_empty_database_uses_gemini_only_for_clarification(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        chat,
        "get_recommendations",
        lambda **kwargs: {
            "success": True,
            "recommendations": [],
            "filters_applied": {},
        },
    )

    def mock_gemini(prompt):
        captured["prompt"] = prompt
        return (
            "I couldn't find a suitable match in the FeelFlix database. "
            "Would you prefer to keep the happy-ending requirement "
            "or broaden the genre?"
        )

    monkeypatch.setattr(chat, "generate_response", mock_gemini)

    result = chat._process_recommendation_request(
        user_message="Suggest an emotional movie",
        parsed_query={},
    )

    assert result["recommendations"] == []
    assert "database" in result["response"].lower()
    assert "clarification" not in result["response"].lower() or result["response"]
    assert "Do not invent" in captured["prompt"]
    assert "Do not invent, name, or recommend any movie" in captured["prompt"]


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


def test_resolve_movie_information_without_pronouns():
    context = _movie_reference_context()

    from app.chatbot.conversation_context import select_recommended_movie
    select_recommended_movie(context, position=1)

    questions = [
        "Who is the director?",
        "Who are the main actors?",
        "What is the cast?",
        "What is the story?",
        "What is the runtime?",
        "What is the rating?",
        "What is the release year?",
        "What is the language?",
        "Is it based on a true story?",
    ]

    for question in questions:
        result = chat._resolve_movie_reference(
            question,
            context,
        )
        assert result == "Dangal", question


@pytest.mark.parametrize(
    "question",
    [
        "Who directed Dangal?",
        "Who are the main actors in Dangal?",
        "What is the runtime of Dangal?",
        "What is the rating of Dangal?",
        "What is the plot of Dangal?",
        "Tell me about the ending of Dangal.",
        "How long is Dangal?",
        "When was Dangal released?",
        "What language is Dangal in?",
        "Is Dangal based on a true story?",
    ],
)
def test_extract_movie_title_from_specific_questions(question):
    assert chat._extract_movie_title(question) == "Dangal"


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

    # Turn 4: Ask a contextual question without using a pronoun.
    fourth = chat.process_chat_message(
        "What is the language?",
        conversation_context=third["conversation_context"],
    )

    assert fourth["success"] is True
    assert detail_calls[-1] == "Dangal"
    assert fourth["conversation_context"]["selected_movie"]["title"] == "Dangal"

    assert [call["requested_title"] for call in explanation_calls] == [
        "Dangal",
        "Dangal",
        "Dangal",
    ]

    # Turn 5: Ask where the selected movie can be watched.
    provider_calls = []
    monkeypatch.setattr(
        chat,
        "_get_movie_watch_providers",
        lambda movie: provider_calls.append(movie["title"]) or "Available on Netflix.",
    )

    fifth = chat.process_chat_message(
        "Where can I watch it?",
        conversation_context=fourth["conversation_context"],
    )

    assert fifth["success"] is True
    assert fifth["response"] == "Available on Netflix."
    assert provider_calls == ["Dangal"]

    # Turn 6: Ask for the selected movie trailer.
    trailer_calls = []
    monkeypatch.setattr(
        chat,
        "_get_movie_trailers",
        lambda movie: trailer_calls.append(movie["title"]) or "Dangal official trailer: https://youtube.com/watch?v=123",
    )

    sixth = chat.process_chat_message(
        "Show me its trailer",
        conversation_context=fifth["conversation_context"],
    )

    assert sixth["success"] is True
    assert "youtube.com/watch?v=123" in sixth["response"]
    assert trailer_calls == ["Dangal"]

    history = sixth["conversation_context"]["conversation_history"]

    assert any(
        item.get("message") == "Tell me about the second one"
        for item in history
    )

    assert any(
        item.get("message") == "Who directed it?"
        for item in history
    )


def test_tmdb_enrichment_adds_director_cast_and_trailers(monkeypatch):
    movie = {"title": "Dangal", "tmdb_id": 1}

    monkeypatch.setattr(
        chat.tmdb_service,
        "get_complete_movie_details",
        lambda tmdb_id: {
            "tmdb_id": 1,
            "director": ["Nitesh Tiwari"],
            "cast": ["Aamir Khan"],
            "videos": [{"name": "Official Trailer", "url": "https://example.com"}],
        },
    )

    result = chat._enrich_movie_with_tmdb(movie)

    assert result["director"] == ["Nitesh Tiwari"]
    assert result["cast"] == ["Aamir Khan"]
    assert result["videos"][0]["name"] == "Official Trailer"
    assert result["tmdb_source"] == "TMDB"
    assert "director" not in movie


def test_tmdb_enrichment_rejects_mismatched_id(monkeypatch):
    movie = {"title": "Dangal", "tmdb_id": 1}

    monkeypatch.setattr(
        chat.tmdb_service,
        "get_complete_movie_details",
        lambda tmdb_id: {
            "tmdb_id": 999,
            "director": ["Wrong Director"],
        },
    )

    result = chat._enrich_movie_with_tmdb(movie)

    assert result == movie
    assert "director" not in result


def test_tmdb_enrichment_skips_missing_id(monkeypatch):
    movie = {"title": "Dangal"}

    def unexpected_call(*args, **kwargs):
        pytest.fail("TMDB must not be called without a TMDB ID.")

    monkeypatch.setattr(
        chat.tmdb_service,
        "get_complete_movie_details",
        unexpected_call,
    )

    assert chat._enrich_movie_with_tmdb(movie) == movie


def test_tmdb_enrichment_failure_preserves_database_movie(monkeypatch):
    movie = {"title": "Dangal", "tmdb_id": 1}

    def tmdb_failure(tmdb_id):
        raise RuntimeError("TMDB unavailable")

    monkeypatch.setattr(
        chat.tmdb_service,
        "get_complete_movie_details",
        tmdb_failure,
    )

    assert chat._enrich_movie_with_tmdb(movie) == movie


def test_watch_provider_request_detection():
    questions = [
        "Where can I watch Dangal?",
        "Where to watch Dangal?",
        "Where is it streaming?",
        "Which OTT platform has Dangal?",
        "Is Dangal available on Netflix?",
        "Where can I watch it?",
    ]

    for question in questions:
        assert chat._is_watch_provider_request(question), question



@pytest.mark.parametrize(
    ("question", "expected_title", "expected_year"),
    [
        (
            "Where can I watch Dangal in India? Is it available on Netflix or Amazon Prime Video?",
            "Dangal",
            None,
        ),
        (
            "Where can I watch Dangal (2016) in India?",
            "Dangal",
            2016,
        ),
        (
            "Where to watch Drishyam 2 (2022)?",
            "Drishyam 2",
            2022,
        ),
        (
            "Where can I watch The Dark Knight?",
            "The Dark Knight",
            None,
        ),
    ],
)
def test_extract_watch_provider_movie_details(
    question,
    expected_title,
    expected_year,
):
    assert chat._extract_watch_provider_movie_details(question) == (
        expected_title,
        expected_year,
    )

def test_watch_providers_formats_all_categories(monkeypatch):
    import json

    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "test-key")
    monkeypatch.setattr(chat.settings, "WATCH_PROVIDER_REGION", "IN")

    responses = [
        {
            "title_results": [{
                "id": 1167599,
                "tmdb_id": 323262,
                "tmdb_type": "movie",
                "type": "movie",
                "year": 2016,
            }]
        },
        [
            {"name": "Netflix", "type": "sub", "region": "IN",
             "format": "4K", "web_url": "https://www.netflix.com/title/123"},
            {"name": "Apple TV", "type": "rent", "region": "IN"},
            {"name": "Google Play", "type": "buy", "region": "IN"},
            {"name": "MX Player", "type": "free", "region": "IN"},
            {"name": "YouTube", "type": "tve", "region": "IN"},
        ],
    ]

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.data).encode("utf-8")

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(chat, "urlopen", fake_urlopen)

    result = chat._get_movie_watch_providers({
        "title": "Holidays",
        "tmdb_id": 323262,
        "year": 2016,
    })

    for expected in (
        "Holidays", "IN", "Netflix", "Apple TV",
        "Google Play", "MX Player", "YouTube",
        "Watchmode", "Checked at (UTC)", "4K",
    ):
        assert expected in result

    assert "https://www.netflix.com/title/123" in result
    assert len(calls) == 2
    assert "search_field=tmdb_movie_id" in calls[0].full_url
    assert "title/1167599/sources/" in calls[1].full_url


def test_watch_providers_without_tmdb_id(monkeypatch):
    import json

    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "test-key")

    responses = [
        {
            "title_results": [{
                "id": 123,
                "name": "Dangal",
                "type": "movie",
                "year": 2016,
            }]
        },
        [
            {
                "name": "Netflix",
                "type": "sub",
                "region": "IN",
                "web_url": "https://www.netflix.com/title/123",
            }
        ],
    ]

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.data).encode("utf-8")

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(chat, "urlopen", fake_urlopen)

    result = chat._get_movie_watch_providers({
        "title": "Dangal",
        "year": 2016,
    })

    assert "Dangal" in result
    assert "Netflix" in result
    assert "Watchmode" in result
    assert len(calls) == 2
    assert "search_field=name" in calls[0].full_url
    assert "search_value=Dangal" in calls[0].full_url
    assert "types=movie" in calls[0].full_url
    assert "title/123/sources/" in calls[1].full_url
    assert "regions=IN" in calls[1].full_url



def test_watch_providers_uses_database_release_year(monkeypatch):
    import json

    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "test-key")
    monkeypatch.setattr(chat.settings, "WATCH_PROVIDER_REGION", "IN")

    responses = [
        {
            "title_results": [
                {"id": 111, "name": "Dangal", "type": "movie", "year": 2014},
                {"id": 222, "name": "Dangal", "type": "movie", "year": 2016},
            ]
        },
        [
            {
                "name": "Netflix",
                "type": "sub",
                "region": "IN",
            }
        ],
    ]

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.data).encode("utf-8")

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(chat, "urlopen", fake_urlopen)

    result = chat._get_movie_watch_providers({
        "title": "Dangal",
        "release_year": 2016,
    })

    assert "Netflix" in result
    assert "title/222/sources/" in calls[1].full_url

def test_watch_providers_without_api_key(monkeypatch):
    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "")

    def unexpected_call(*args, **kwargs):
        pytest.fail("Watchmode must not be called without an API key.")

    monkeypatch.setattr(chat, "urlopen", unexpected_call)

    result = chat._get_movie_watch_providers({
        "title": "Dangal",
        "tmdb_id": 1,
    })

    assert "not configured" in result


def test_watch_providers_without_region_data(monkeypatch):
    import json

    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "test-key")

    responses = [
        {
            "title_results": [{
                "id": 123,
                "tmdb_id": 1,
                "tmdb_type": "movie",
                "type": "movie",
                "year": 2016,
            }]
        },
        [],
    ]

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.data).encode("utf-8")

    def fake_urlopen(request, timeout):
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(chat, "urlopen", fake_urlopen)

    result = chat._get_movie_watch_providers({
        "title": "Dangal",
        "tmdb_id": 1,
        "year": 2016,
    })

    assert "does not prove" in result
    assert "Watchmode" in result


def test_watch_providers_api_failure(monkeypatch):
    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "test-key")

    def provider_failure(*args, **kwargs):
        raise RuntimeError("Simulated Watchmode failure")

    monkeypatch.setattr(chat, "urlopen", provider_failure)

    result = chat._get_movie_watch_providers({
        "title": "Dangal",
        "tmdb_id": 1,
    })

    assert "couldn't check streaming availability" in result



def test_watch_providers_ignores_malformed_source_records(monkeypatch):
    import json

    monkeypatch.setattr(chat.settings, "WATCHMODE_API_KEY", "test-key")
    monkeypatch.setattr(chat.settings, "WATCH_PROVIDER_REGION", "IN")

    responses = [
        {
            "title_results": [{
                "id": 123,
                "tmdb_id": 1,
                "tmdb_type": "movie",
                "type": "movie",
                "year": 2016,
            }]
        },
        [
            None,
            "invalid",
            {},
            {"name": "Unknown Provider", "type": "invalid", "region": "IN"},
            {"name": "Netflix", "type": "sub", "region": "IN"},
        ],
    ]

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.data).encode("utf-8")

    def fake_urlopen(request, timeout):
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(chat, "urlopen", fake_urlopen)

    result = chat._get_movie_watch_providers({
        "title": "Dangal",
        "tmdb_id": 1,
        "year": 2016,
    })

    assert "Netflix" in result
    assert "Unknown Provider" not in result

def test_movie_comparison_uses_database_records(monkeypatch):
    comparison_calls = []

    comparison_result = {
        "success": True,
        "total_requested": 2,
        "movies": [
            {
                "requested_title": "Dangal",
                "found": True,
                "movie": {
                    "title": "Dangal",
                    "release_year": 2016,
                    "rating": 8.3,
                    "runtime": 161,
                    "language": "Hindi",
                    "genres": ["Drama", "Sport"],
                },
            },
            {
                "requested_title": "Airlift",
                "found": True,
                "movie": {
                    "title": "Airlift",
                    "release_year": 2016,
                    "rating": 7.9,
                    "runtime": 126,
                    "language": "Hindi",
                    "genres": ["Drama", "Thriller"],
                },
            },
        ],
    }

    def fake_comparison(titles):
        comparison_calls.append(titles)
        return comparison_result

    monkeypatch.setattr(
        chat,
        "_compare_movies_in_database",
        fake_comparison,
    )

    monkeypatch.setattr(
        chat,
        "parse_user_query",
        lambda *args, **kwargs: {
            "intent": "movie_comparison",
            "request_type": "movie_comparison",
            "movie_titles": ["Dangal", "Airlift"],
            "needs_clarification": False,
        },
    )

    def unexpected_gemini_call(*args, **kwargs):
        pytest.fail("Movie comparison must use database records.")

    monkeypatch.setattr(
        chat,
        "generate_response",
        unexpected_gemini_call,
    )

    result = chat.process_chat_message(
        user_message="Compare Dangal and Airlift",
    )

    assert result["success"] is True
    assert comparison_calls == [["Dangal", "Airlift"]]
    assert result["database_result"] == comparison_result
    assert "Dangal" in result["response"]
    assert "Airlift" in result["response"]
    assert "8.3" in result["response"]
    assert "7.9" in result["response"]


def test_trailer_request_detection():
    for question in ["Show me the trailer", "Can I see its trailer?", "Show the official trailer for Dangal", "Play the teaser"]:
        assert chat._is_trailer_request(question)


def test_non_trailer_request_detection():
    for question in ["Tell me about Dangal", "Who directed it?", "Where can I watch it?"]:
        assert not chat._is_trailer_request(question)


def test_movie_trailer_response_formatting(monkeypatch):
    monkeypatch.setattr(chat, "_enrich_movie_with_tmdb", lambda movie: {"title": "Dangal", "videos": [{"name": "Official Trailer", "type": "Trailer", "url": "https://youtube.com/watch?v=123"}, {"name": "Invalid", "type": "Behind the Scenes", "url": "https://example.com"}]})
    result = chat._get_movie_trailers({"title": "Dangal"})
    assert "Dangal" in result
    assert "Official Trailer" in result
    assert "https://youtube.com/watch?v=123" in result
    assert "Behind the Scenes" not in result


# ---------------------------------------------------------
# PENDING CLARIFICATION RESOLVER TESTS
# ---------------------------------------------------------

def test_clarification_resolves_movie_title_intent():
    question = (
        'Do you mean a movie titled "Happy", '
        'or would you like movie recommendations that make you feel happy?'
    )

    result = chat._resolve_pending_clarification(
        "I mean the movie itself",
        question,
    )

    assert result == "Tell me about Happy"


def test_clarification_resolves_mood_recommendation_intent():
    question = (
        'Do you mean a movie titled "Happy", '
        'or would you like movie recommendations that make you feel happy?'
    )

    result = chat._resolve_pending_clarification(
        "I want mood recommendations",
        question,
    )

    assert result == "Recommend movies that make me feel Happy"


def test_clarification_does_not_guess_unclear_answer():
    question = (
        'Do you mean a movie titled "Happy", '
        'or would you like movie recommendations that make you feel happy?'
    )

    result = chat._resolve_pending_clarification(
        "Yes",
        question,
    )

    assert result is None


def test_movie_title_clarification_completes_movie_details_flow(monkeypatch):
    context = chat.create_conversation_context()

    context["pending_clarification"] = (
        'Do you mean a movie titled "Happy", '
        'or would you like movie recommendations that make you feel happy?'
    )
    context["last_assistant_question"] = context["pending_clarification"]

    movie = {
        "id": 501,
        "title": "Happy",
        "release_year": 2006,
        "language": "Hindi",
        "rating": 6.5,
    }

    detail_calls = []

    def fake_movie_details(title):
        detail_calls.append(title)
        return movie

    monkeypatch.setattr(
        chat,
        "_get_movie_details",
        fake_movie_details,
    )

    monkeypatch.setattr(
        chat,
        "_generate_gemini_movie_explanation",
        lambda **kwargs: f"Here are the details about {kwargs['requested_title']}.",
    )

    # Turn 1: User clarifies that Happy is a movie title.
    result = chat.process_chat_message(
        "I mean the movie itself",
        conversation_context=context,
    )

    assert result["success"] is True
    assert detail_calls == ["Happy"]
    assert "details about Happy" in result["response"]

    updated_context = result["conversation_context"]

    assert updated_context["selected_movie"]["title"] == "Happy"
    assert updated_context["pending_clarification"] is None
    assert updated_context["last_assistant_question"] is None


def test_mood_clarification_completes_recommendation_flow(monkeypatch):
    context = chat.create_conversation_context()

    context["pending_clarification"] = (
        'Do you mean a movie titled "Happy", '
        'or would you like movie recommendations that make you feel happy?'
    )
    context["last_assistant_question"] = context["pending_clarification"]

    parsed_messages = []
    recommendation_calls = []
    detail_calls = []

    def fake_parse(message, **kwargs):
        parsed_messages.append(message)
        return {
            "intent": "recommendation",
            "needs_clarification": False,
        }

    def fake_recommendations(**kwargs):
        recommendation_calls.append(kwargs)
        return {
            "response": "Here are some movies to make you feel happy.",
            "recommendations": [{"id": 601, "title": "Airlift"}],
            "recommendation_result": {"success": True},
            "conversation_context": kwargs["conversation_context"],
        }

    monkeypatch.setattr(chat, "parse_user_query", fake_parse)
    monkeypatch.setattr(
        chat,
        "_is_movie_search_request",
        lambda message: False,
    )
    monkeypatch.setattr(
        chat,
        "_process_recommendation_request",
        fake_recommendations,
    )
    monkeypatch.setattr(
        chat,
        "_get_movie_details",
        lambda title: detail_calls.append(title),
    )

    result = chat.process_chat_message(
        "I want mood recommendations",
        conversation_context=context,
    )

    assert result["success"] is True
    assert parsed_messages == [
        "Recommend movies that make me feel Happy"
    ]
    assert len(recommendation_calls) == 1
    assert recommendation_calls[0]["parsed_query"]["intent"] == "recommendation"
    assert detail_calls == []
    assert result["recommendations"][0]["title"] == "Airlift"
    assert result["conversation_context"]["pending_clarification"] is None
    assert result["conversation_context"]["last_assistant_question"] is None


def test_general_conversation_prompt_includes_only_latest_ten_previous_messages():
    history = [
        {"role": "user", "message": f"previous message {i}"}
        for i in range(12)
    ]
    history.append({
        "role": "user",
        "message": "current unique message",
    })

    prompt = chat._build_response_prompt(
        user_message="current unique message",
        parsed_query={},
        conversation_context={"conversation_history": history},
    )

    conversation_section = prompt.split(
        "RECENT CONVERSATION:",
        1,
    )[1].split(
        "Write a helpful and natural response.",
        1,
    )[0]

    assert "user: previous message 0\n" not in conversation_section
    assert "user: previous message 1\n" not in conversation_section

    for i in range(2, 12):
        assert f"user: previous message {i}\n" in conversation_section

    assert prompt.count("current unique message") == 1


def test_general_conversation_prompt_handles_empty_history():
    prompt = chat._build_response_prompt(
        user_message="Hello FeelFlix",
        parsed_query={},
        conversation_context={"conversation_history": []},
    )

    assert "RECENT CONVERSATION:" in prompt
    assert "Hello FeelFlix" in prompt


def test_general_conversation_prompt_handles_invalid_history():
    prompt = chat._build_response_prompt(
        user_message="Hello FeelFlix",
        parsed_query={},
        conversation_context={"conversation_history": "invalid history"},
    )

    assert "RECENT CONVERSATION:" in prompt
    assert "Hello FeelFlix" in prompt


def test_database_statistics_message_is_saved_once(monkeypatch):
    from app.chatbot.conversation_context import create_conversation_context

    monkeypatch.setattr(
        chat,
        "_get_database_statistics",
        lambda: {"total_movies": 100},
    )
    monkeypatch.setattr(
        chat,
        "_format_statistics_response",
        lambda result: "Your database contains 100 movies.",
    )

    context = create_conversation_context()

    result = chat.process_chat_message(
        user_message="Show database statistics",
        conversation_context=context,
    )

    history = result["conversation_context"]["conversation_history"]

    user_messages = [
        item for item in history
        if item["role"] == "user"
    ]

    assistant_messages = [
        item for item in history
        if item["role"] == "assistant"
    ]

    assert result["success"] is True
    assert len(user_messages) == 1
    assert user_messages[0]["message"] == "Show database statistics"
    assert len(assistant_messages) == 1
    assert "100 movies" in assistant_messages[0]["message"]


def test_mood_direction_confirmation_recognizes_affirmative_typo():
    context = {
        "conversation_history": [{
            "role": "assistant",
            "message": (
                "Would you like a movie that matches this thoughtful mood, "
                "or something that helps shift your spirits to a different feeling?"
            ),
        }],
    }

    assert chat._is_mood_direction_confirmation("yaa sugggest plz", context)
    assert chat._is_mood_direction_confirmation("yes please", context)
    assert chat._is_mood_direction_confirmation("sure", context)


def test_mood_direction_confirmation_rejects_unrelated_or_negative_replies():
    context = {
        "conversation_history": [{
            "role": "assistant",
            "message": "Would you like a movie that matches your mood or shifts it?",
        }],
    }

    assert not chat._is_mood_direction_confirmation(
        "no, something different",
        context,
    )
    assert not chat._is_mood_direction_confirmation(
        "hello there",
        context,
    )


def test_mood_direction_confirmation_requires_the_matching_question():
    context = {
        "conversation_history": [{
            "role": "assistant",
            "message": "Would you like to know more about this movie?",
        }],
    }

    assert not chat._is_mood_direction_confirmation("yes please", context)


@pytest.mark.parametrize(
    ("question", "expected_title"),
    [
        ("Is Dangal on Netflix?", "Dangal"),
        ("Dangal is streaming where?", "Dangal"),
        ("Tell me where I can watch Dangal.", "Dangal"),
        ("Streaming platforms for Dangal?", "Dangal"),
        ("Can I watch Dangal on Prime Video?", "Dangal"),
    ],
)
def test_watch_provider_additional_question_phrases(question, expected_title):
    assert chat._is_watch_provider_request(question) is True
    assert chat._extract_watch_provider_movie_details(question) == (
        expected_title,
        None,
    )


def test_standalone_watch_request_uses_database_movie(monkeypatch):
    movie = {
        "id": 102,
        "title": "Dangal",
        "release_year": 2016,
    }
    lookup_calls = []
    provider_calls = []

    monkeypatch.setattr(
        chat,
        "_get_movie_details",
        lambda title: lookup_calls.append(title) or {"movie": movie},
    )
    monkeypatch.setattr(
        chat,
        "_get_single_movie_record",
        lambda result: result.get("movie"),
    )
    monkeypatch.setattr(
        chat,
        "_get_movie_watch_providers",
        lambda selected: provider_calls.append(selected) or "Available on Netflix.",
    )

    result = chat.process_chat_message("Where can I watch Dangal?")

    assert result["success"] is True
    assert result["response"] == "Available on Netflix."
    assert lookup_calls == ["Dangal"]
    assert provider_calls == [movie]
    assert result["conversation_context"]["selected_movie"]["title"] == "Dangal"


def test_year_specific_watch_request_uses_year_lookup(monkeypatch):
    movie = {
        "id": 102,
        "title": "Dangal",
        "release_year": 2016,
    }
    year_lookup_calls = []
    provider_calls = []

    monkeypatch.setattr(
        chat,
        "_get_movie_details_by_year",
        lambda title, year: (
            year_lookup_calls.append((title, year)) or {"movie": movie}
        ),
    )
    monkeypatch.setattr(
        chat,
        "_get_single_movie_record",
        lambda result: result.get("movie"),
    )
    monkeypatch.setattr(
        chat,
        "_get_movie_watch_providers",
        lambda selected: provider_calls.append(selected) or "Available on Netflix.",
    )

    result = chat.process_chat_message(
        "Where can I watch Dangal (2016)?"
    )

    assert result["success"] is True
    assert result["response"] == "Available on Netflix."
    assert year_lookup_calls == [("Dangal", 2016)]
    assert provider_calls == [movie]


def test_ambiguous_watch_request_asks_user_to_choose(monkeypatch):
    matches = [
        {"title": "Dangal", "release_year": 2016},
        {"title": "Dangal", "release_year": 2020},
    ]
    provider_calls = []

    monkeypatch.setattr(
        chat,
        "_get_movie_details",
        lambda title: {
            "multiple_matches": True,
            "matches": matches,
        },
    )
    monkeypatch.setattr(
        chat,
        "_get_single_movie_record",
        lambda result: None,
    )
    monkeypatch.setattr(
        chat,
        "_get_movie_watch_providers",
        lambda movie: provider_calls.append(movie) or "Unexpected",
    )

    result = chat.process_chat_message("Where can I watch Dangal?")

    assert result["success"] is True
    assert "multiple matches" in result["response"].lower()
    assert "2016" in result["response"]
    assert "2020" in result["response"]
    assert provider_calls == []
