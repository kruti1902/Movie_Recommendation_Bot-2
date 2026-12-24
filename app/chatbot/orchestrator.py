"""
FeelFlix AI Assistant orchestration.

Centralises routing decisions while reusing the existing
query parser, conversation context and movie services.
"""

from typing import Any, Dict, Optional


RECOMMENDATION_INTENTS = {
    "recommendation",
    "movie_search",
    "emotion_based_recommendation",
    "mood_transformation",
    "story_based_recommendation",
    "genre_based_recommendation",
    "mixed_emotion_recommendation",
}

RECOMMENDATION_REQUEST_TYPES = {
    "recommendation",
    "movie_recommendation",
    "emotion_based",
    "mood_transformation",
    "genre_based",
    "story_based",
}


def resolve_route(
    user_message: str,
    parsed_query: Optional[Dict[str, Any]] = None,
    movie_title: Optional[str] = None,
    is_statistics: bool = False,
    is_watch_provider: bool = False,
    is_movie_search: bool = False,
    is_similar_movies: bool = False,
) -> Dict[str, Any]:
    """
    Resolve the appropriate existing FeelFlix handler.

    Priority:
    1. Database statistics
    2. OTT availability
    3. Movie details
    4. Movie database search
    5. Clarification
    6. Recommendations
    7. General conversation
    """

    query = (
        parsed_query
        if isinstance(parsed_query, dict)
        else {}
    )

    intent = str(
        query.get("intent") or "general_conversation"
    ).strip().lower()

    request_type = str(
        query.get("request_type") or ""
    ).strip().lower()

    if is_statistics:
        handler = "database_statistics"

    elif is_watch_provider:
        handler = "watch_providers"

    elif (
        intent == "movie_comparison"
        or request_type == "movie_comparison"
    ):
        handler = "movie_comparison"

    elif is_similar_movies:
        handler = "similar_movies"

    elif movie_title:
        handler = "movie_details"

    elif is_movie_search:
        handler = "movie_search"

    elif (
        query.get("needs_clarification")
        or query.get("clarification_needed")
    ):
        handler = "clarification"

    elif (
        intent in RECOMMENDATION_INTENTS
        or request_type in RECOMMENDATION_REQUEST_TYPES
    ):
        handler = "recommendations"

    else:
        handler = "general_conversation"

    return {
        "handler": handler,
        "intent": intent,
        "request_type": request_type,
        "movie_title": movie_title,
        "requires_gemini_response": (
            handler == "general_conversation"
        ),
        "uses_database": handler in {
            "database_statistics",
            "watch_providers",
            "movie_details",
            "movie_search",
            "movie_comparison",
            "similar_movies",
            "recommendations",
        },
    }
