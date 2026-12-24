from app.chatbot.orchestrator import resolve_route


def test_statistics_route():
    result = resolve_route("show database statistics", is_statistics=True)
    assert result["handler"] == "database_statistics"


def test_ott_route():
    result = resolve_route(
        "where can I watch Dangal?",
        is_watch_provider=True,
        movie_title="Dangal",
    )
    assert result["handler"] == "watch_providers"


def test_movie_details_route():
    result = resolve_route(
        "tell me about Dangal",
        movie_title="Dangal",
    )
    assert result["handler"] == "movie_details"


def test_movie_search_route():
    result = resolve_route(
        "search for comedy movies",
        is_movie_search=True,
    )
    assert result["handler"] == "movie_search"


def test_clarification_route():
    result = resolve_route(
        "recommend something",
        parsed_query={"needs_clarification": True},
    )
    assert result["handler"] == "clarification"


def test_recommendation_route():
    result = resolve_route(
        "suggest romantic movies",
        parsed_query={"intent": "genre_based_recommendation"},
    )
    assert result["handler"] == "recommendations"


def test_general_conversation_route():
    result = resolve_route(
        "hello, how are you?",
        parsed_query={"intent": "general_conversation"},
    )
    assert result["handler"] == "general_conversation"
    assert result["requires_gemini_response"] is True


def test_ott_route_has_database_flag():
    result = resolve_route(
        "where can I watch Dangal?",
        is_watch_provider=True,
        movie_title="Dangal",
    )
    assert result["uses_database"] is True


def test_movie_comparison_route():
    result = resolve_route(
        "Compare Dangal and Airlift",
        parsed_query={
            "intent": "movie_comparison",
            "request_type": "movie_comparison",
            "movie_titles": ["Dangal", "Airlift"],
        },
    )
    assert result["handler"] == "movie_comparison"
    assert result["uses_database"] is True


def test_movie_comparison_takes_priority_over_movie_details():
    result = resolve_route(
        "Compare Dangal and Airlift",
        parsed_query={"intent": "movie_comparison"},
        movie_title="Dangal",
    )
    assert result["handler"] == "movie_comparison"


def test_movie_comparison_request_type_route():
    result = resolve_route(
        "Compare these movies",
        parsed_query={"request_type": "movie_comparison"},
    )
    assert result["handler"] == "movie_comparison"
    assert result["uses_database"] is True
