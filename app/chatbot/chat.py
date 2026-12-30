"""
FeelFlix - Main Chatbot Controller

Connects:
1. Hybrid query parser
2. Emotion engine
3. Conversation context
4. Movie recommendation pipeline
5. Database question handling
6. Movie information and search
7. Gemini response generation
"""

from sqlalchemy import or_, func

import logging
import re
import time
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from functools import wraps

from app.chatbot.query_parser import (
    parse_user_query,
    detect_language,
)

from app.chatbot.orchestrator import resolve_route

from app.chatbot.conversation_context import (
    create_conversation_context,
    update_conversation_context,
    add_assistant_message,
    add_user_message,
    get_conversation_summary,
    update_recommendation_history,
    select_recommended_movie,
)

from app.llm import generate_response, stream_response
from app.db import SessionLocal
from app.models import Movie
from app.ml.index_manager import get_hybrid_recommender
from app.services.retrieval_service import retrieve_similar_movies
from app.config import settings

from app.services.recommendation_service import (
    get_recommendations,
    prepare_ranked_recommendations,
)

from app.services.response_service import (
    generate_recommendation_response,
)

from app.services import tmdb_service

from app.services.movie_query_service import (
    get_database_statistics,
    get_movie_details,
    compare_movies,
    search_movies,
    serialize_movie,
)


logger = logging.getLogger(__name__)


def log_chat_duration(function):
    """Log total chatbot request duration without changing its behaviour."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            logger.info(
                "PERF total_chat_request_ms=%.2f",
                (time.perf_counter() - started) * 1000,
            )

    return wrapper



# --------------------------------------------------
# RECOMMENDATION INTENTS
# --------------------------------------------------

RECOMMENDATION_INTENTS = {
    "movie_search",
    "emotion_based_recommendation",
    "mood_transformation",
    "story_based_recommendation",
    "genre_based_recommendation",
    "mixed_emotion_recommendation",
}


# --------------------------------------------------
# DATABASE QUESTION DETECTION
# --------------------------------------------------

STATISTICS_KEYWORDS = (
    "how many movies",
    "how many films",
    "total movies",
    "total films",
    "number of movies",
    "number of films",
    "movie count",
    "film count",
    "database statistics",
    "database stats",
    "database size",
    "how large is your database",
    "how many records",
    "total records",
)


def _is_statistics_request(user_message):
    """Detect questions asking for movie database statistics."""

    message = user_message.lower().strip()

    return any(
        keyword in message
        for keyword in STATISTICS_KEYWORDS
    )


def _get_database_statistics():
    """Retrieve actual statistics from PostgreSQL."""

    db = SessionLocal()

    try:
        statistics = get_database_statistics(db)

        if not isinstance(statistics, dict):
            raise RuntimeError(
                "Database statistics returned an invalid result."
            )

        return statistics

    finally:
        db.close()


def _format_statistics_response(statistics):
    """Create a factual response using actual database statistics."""

    total_movies = statistics.get("total_movies", 0)
    average_rating = statistics.get("average_rating")
    average_runtime = statistics.get("average_runtime_minutes")
    earliest_year = statistics.get("earliest_release_year")
    latest_year = statistics.get("latest_release_year")
    embeddings = statistics.get("movies_with_embeddings", 0)
    emotion_tags = statistics.get("movies_with_emotion_tags", 0)

    return (
        f"FeelFlix currently has **{total_movies:,} movies** "
        "in its database.\n\n"
        "Here are some additional database statistics:\n"
        f"- Average movie rating: {average_rating if average_rating is not None else 'Unavailable'}\n"
        f"- Average runtime: {average_runtime if average_runtime is not None else 'Unavailable'} minutes\n"
        f"- Oldest release year: {earliest_year if earliest_year is not None else 'Unavailable'}\n"
        f"- Latest release year: {latest_year if latest_year is not None else 'Unavailable'}\n"
        f"- Movies with embeddings: {embeddings}\n"
        f"- Movies with emotion tags: {emotion_tags}"
    )


# --------------------------------------------------
# MOVIE DETAILS DETECTION
# --------------------------------------------------

MOVIE_DETAILS_PATTERNS = (
    r"^who\s+(?:directed|is the director of|stars in|is starring in)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^who\s+are\s+(?:the\s+)?(?:main\s+)?(?:actors|cast)\s+(?:of|in)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^what(?: is|'s)\s+(?:the\s+)?(?:director|cast|main actors|story|plot|runtime|duration|rating|genre|release year|release date|year|language|ending|producer|writer|music|soundtrack)\s+(?:of|for|in)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^(?:tell me about|explain|describe)\s+(?:the\s+)?(?:story|plot|ending|cast|characters|director|actors)\s+(?:of|in)\s+(.+?)[?.!]*$",
    r"^how long is\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^when was\s+(.+?)\s+released[?.!]*$",
    r"^what language is\s+(.+?)\s+in[?.!]*$",
    r"^is\s+(.+?)\s+(?:based on a true story|a true story)[?.!]*$",
    r"^(?:tell me about|details about|details of|information about|info about|know about)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^(?:what is|what's|describe)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^(?:show me|find)\s+(?:the details of|details about)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
)



def _is_watch_provider_request(user_message):
    """Detect direct streaming availability questions for a single movie."""

    if not isinstance(user_message, str):
        return False

    message = user_message.lower().strip()

    # Recommendation requests must remain in the existing recommendation flow.
    if re.match(
        r"^(?:(?:please|can you|could you|would you)\s+)?"
        r"(?:recommend|suggest)\b",
        message,
    ):
        return False

    # Group streaming requests belong to the recommendation flow.
    if re.search(r"\b(them|these|those|each of them)\b", message):
        return False

    streaming_terms = (
        "watch", "stream", "streaming", "ott",
        "netflix", "prime video", "amazon prime",
        "hotstar", "disney+", "jio cinema", "zee5",
    )

    availability_terms = (
        "where", "which", "what", "available",
        "availability", "can i", "can we",
        "tell me", "show me", "find", "platform",
        "provider",
    )

    has_availability_term = (
        any(term in message for term in availability_terms)
        or message.startswith(("is ", "are "))
    )

    return (
        any(term in message for term in streaming_terms)
        and has_availability_term
    )


def _extract_watch_provider_movie_details(user_message):
    """Extract a single movie title and optional release year from an OTT question."""

    if not isinstance(user_message, str):
        return None, None

    message = user_message.strip()

    patterns = (
        r'^(?:can\s+(?:i|we)\s+)?(?:watch|stream)\s+(.+)$',
        r'^(?:where\s+can\s+(?:i|we)\s+)?(?:watch|stream)\s+(.+)$',
        r'^where\s+to\s+(?:watch|stream)\s+(.+)$',
        r'^(?:is|can)\s+(.+?)\s+(?:available|streaming)\s+on\b.*$',
        r'^where\s+is\s+(.+?)\s+streaming\b.*$',
        r'^(?:check|find|tell|show)\s+(?:me\s+)?(?:where\s+to\s+watch|where\s+to\s+stream)\s+(.+)$',
        r'^(?:check|find|tell|show)\s+(?:me\s+)?(?:the\s+)?(?:ott|streaming)\s+(?:availability\s+)?for\s+(.+)$',
        r'^is\s+(.+?)\s+on\s+(?:netflix|prime video|amazon prime|amazon|hotstar|disney\+?|jio cinema|zee5)\b.*$',
        r'^(.+?)\s+is\s+(?:streaming|available)\s+where\s*\??$',
        r'^(?:tell|show|find|check)\s+me\s+where\s+(?:i|we)\s+can\s+(?:watch|stream)\s+(.+)$',
        r'^(?:streaming|ott)\s+platforms?\s+for\s+(.+)$',
    )

    candidate = None

    for pattern in patterns:
        match = re.match(pattern, message, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            break

    if not candidate:
        return None, None

    candidate = candidate.split("?", 1)[0]

    candidate = re.split(
        r'\s+(?:in|for)\s+(?:india|the\s+uk|uk|usa|us|united states)\b',
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    candidate = re.split(
        r'\s+(?:on|from)\s+(?:netflix|prime video|amazon prime|amazon|hotstar|disney\+?|jio cinema|zee5)\b',
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    candidate = candidate.strip(" \t-–—.,!?")

    year_match = re.search(
        r'\s*[\(\[\{]?\s*((?:18|19|20)\d{2})\s*[\)\]\}]?\s*$',
        candidate,
    )

    year = int(year_match.group(1)) if year_match else None

    if year_match:
        candidate = candidate[:year_match.start()]

    title = candidate.strip(" \t-–—()[]{}.,!?\"'")

    return (title, year) if title else (None, None)



def _is_trailer_request(user_message):
    """Detect requests for movie trailers or teasers."""

    if not isinstance(user_message, str):
        return False

    patterns = (
        r"\btrailer\b",
        r"\bteaser\b",
        r"\bofficial\s+video\b",
        r"\bmovie\s+video\b",
    )

    return any(
        re.search(pattern, user_message, flags=re.IGNORECASE)
        for pattern in patterns
    )


def _is_movie_comparison_request(user_message):
    """Detect explicit requests to compare multiple movies."""

    if not isinstance(user_message, str):
        return False

    patterns = (
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifference between\b",
        r"\bwhich is better\b",
        r"\bversus\b",
        r"\bvs\.?\b",
    )

    return any(
        re.search(pattern, user_message, flags=re.IGNORECASE)
        for pattern in patterns
    )



def _is_similar_movies_request(user_message):
    """Detect requests for movies similar to a referenced movie."""
    if not isinstance(user_message, str):
        return False

    patterns = (
        r"\bsimilar\s+(?:movies|films)\b",
        r"\b(?:movies|films)\s+similar\s+to\b",
        r"\bsomething\s+similar\b",
        r"\bmore\s+(?:movies|films)\s+like\b",
        r"\bmovies?\s+like\b",
        r"\bfilms?\s+like\b",
        r"\brecommend\s+.*\bsimilar\b",
    )

    return any(
        re.search(pattern, user_message, flags=re.IGNORECASE)
        for pattern in patterns
    )


def _extract_similar_movie_title(user_message):
    """Extract an explicitly named movie from a similarity request."""
    if not isinstance(user_message, str):
        return None

    patterns = (
        r"^(?:show me|find|recommend|suggest|get)\s+(?:some\s+)?(?:movies|films)\s+(?:similar to|like)\s+(.+?)[?.]*$",
        r"^(?:some\s+)?(?:movies|films)\s+(?:similar to|like)\s+(.+?)[?.]*$",
        r"^(?:show me|find|recommend|suggest|get)\s+(?:some\s+)?similar\s+(?:movies|films)\s+(?:to|like)\s+(.+?)[?.]*$",
        r"^(?:similar\s+(?:movies|films))\s+(?:to|like)\s+(.+?)[?.]*$",
    )

    for pattern in patterns:
        match = re.match(pattern, user_message.strip(), flags=re.IGNORECASE)
        if match:
            title = match.group(1).strip().strip(chr(34) + chr(39) + "?.")
            if title.lower() not in {"it", "this", "that", "these", "those", "them"}:
                return title or None

    return None

def _extract_movie_title(user_message):
    """Extract a movie title from common movie-information questions."""

    message = user_message.strip()

    for pattern in MOVIE_DETAILS_PATTERNS:
        match = re.match(
            pattern,
            message,
            flags=re.IGNORECASE,
        )

        if match:
            title = match.group(1).strip(" \"'?.!")

            if title:
                return title

    return None


def _resolve_movie_reference(user_message, conversation_context):
    """Resolve numbered and pronoun references to recent recommendations."""

    if not isinstance(user_message, str):
        return None

    message = user_message.lower().strip()

    positions = {
        "first": 1, "1st": 1, "one": 1,
        "second": 2, "2nd": 2, "two": 2,
        "third": 3, "3rd": 3, "three": 3,
        "fourth": 4, "4th": 4, "four": 4,
        "fifth": 5, "5th": 5, "five": 5,
    }

    position_match = re.search(
        r"\b(?:the\s+)?(first|1st|one|second|2nd|two|third|3rd|three|fourth|4th|four|fifth|5th|five|last)\s+(?:one|movie|film)\b",
        message,
    )

    if position_match:
        token = position_match.group(1)
        movies = conversation_context.get("last_recommendation_movies", [])

        position = len(movies) if token == "last" else positions.get(token)

        if position is None or not (1 <= position <= len(movies)):
            return None

        context = select_recommended_movie(
            conversation_context,
            position=position,
        )

        selected = context.get("selected_movie")
        if isinstance(selected, dict) and selected.get("title"):
            return selected["title"]

        return None

    selected = conversation_context.get("selected_movie")

    if not isinstance(selected, dict) or not selected.get("title"):
        return None

    reference_patterns = (
        r"\b(it|its|that movie|that film|this movie|this film)\b",
        r"\b(the selected movie|the selected film)\b",
    )

    contextual_detail_patterns = (
        r"^who\s+(?:directed|is the director of|is the director)\b",
        r"^who\s+are\s+the\s+(?:main\s+)?actors\b",
        r"^who\s+is\s+in\b",
        r"^(?:what is|what's)\s+the\s+(?:director|cast|main actors|story|plot|runtime|duration|rating|genre|release year|release date|year|language|ending|producer|writer|music|soundtrack)\b",
        r"^(?:tell me about|explain|describe)\s+the\s+(?:story|plot|ending|cast|characters|director|actors)\b",
        r"^how long is\b",
        r"^when was it released\b",
        r"^what language is it in\b",
        r"^is it based on a true story\b",
        r"^what happens in it\b",
    )

    if (
        any(re.search(pattern, message) for pattern in reference_patterns)
        or any(
            re.search(pattern, message)
            for pattern in contextual_detail_patterns
        )
    ):
        return selected.get("title")

    return None


# --------------------------------------------------
# GENERAL MOVIE SEARCH
# --------------------------------------------------

def _is_movie_search_request(user_message):
    """Detect general movie database search requests."""

    message = user_message.lower().strip()

    search_keywords = (
        "search for movies",
        "search movies",
        "find movies",
        "find films",
        "show me movies",
        "show movies",
        "movies about",
        "films about",
        "movie about",
        "films related to",
        "movies related to",
    )

    return any(
        keyword in message
        for keyword in search_keywords
    )


def _extract_search_text(user_message):
    """Extract the search phrase from a general movie search."""

    message = user_message.strip()

    patterns = (
        r"^(?:search for movies|search movies|find movies|find films|show me movies|show movies)\s+(?:about\s+|related to\s+)?(.+?)[?.!]*$",
        r"^(?:movies|films|movie|film)\s+(?:about|related to)\s+(.+?)[?.!]*$",
    )

    for pattern in patterns:
        match = re.match(
            pattern,
            message,
            flags=re.IGNORECASE,
        )

        if match:
            search_text = match.group(1).strip(" \"'?!.")

            if search_text:
                return search_text

    return None


def _search_movie_database(search_text):
    """Search actual movie records in PostgreSQL."""

    db = SessionLocal()

    try:
        return search_movies(
            db=db,
            search_text=search_text,
            limit=10,
        )

    finally:
        db.close()


def _compare_movies_in_database(titles):
    """Retrieve movie comparison records from PostgreSQL."""

    db = SessionLocal()

    try:
        return compare_movies(
            db=db,
            titles=titles,
        )

    finally:
        db.close()


def _format_movie_comparison_results(result):
    """Format comparisons using verified database records only."""

    if not isinstance(result, dict) or not result.get("success"):
        return "I couldn't complete the movie comparison right now."

    entries = result.get("movies", [])

    if not entries:
        return "I couldn't find movie records to compare."

    response = ["Here's a comparison based on the FeelFlix database:"]

    fields = [
        ("Year", "release_year"),
        ("Rating", "rating"),
        ("Runtime (minutes)", "runtime"),
        ("Language", "language"),
        ("Genres", "genres"),
        ("Content rating", "content_rating"),
        ("Ending type", "ending_type"),
        ("Emotional tone", "emotional_tone"),
        ("Themes", "themes"),
        ("Storyline", "storyline"),
        ("Where to watch", "streaming_providers"),
    ]

    for entry in entries:
        requested_title = entry.get("requested_title", "Unknown title")
        movie = entry.get("movie")

        response.append(f"\n**{requested_title}**")

        if not entry.get("found") or not isinstance(movie, dict):
            if isinstance(movie, dict) and movie.get("multiple_matches"):
                response.append(
                    "I found multiple matching records. "
                    "Please clarify which movie you mean."
                )
            else:
                response.append(
                    "No unique matching movie was found in the database."
                )
            continue

        for label, field in fields:
            value = movie.get(field)

            if value is None or value == "" or value == []:
                continue

            if isinstance(value, list):
                value = ", ".join(str(item) for item in value)

            response.append(f"- {label}: {value}")

    response.append(
        "\nThis comparison uses available FeelFlix database information."
    )

    return "\n".join(response)

def _format_movie_search_results(movies, search_text):
    """Format database movie search results."""

    if not movies:
        return (
            f"I couldn't find any movies matching **{search_text}** "
            "in the FeelFlix database."
        )

    response = [
        f"Here are movies matching **{search_text}**:"
    ]

    for movie in movies:

        title = movie.get("title", "Unknown title")
        year = movie.get("release_year")
        rating = movie.get("rating")
        genres = movie.get("genres")

        details = []

        if year:
            details.append(str(year))

        if genres:
            if isinstance(genres, list):
                genres = ", ".join(
                    str(item) for item in genres
                )

            details.append(str(genres))

        if rating is not None:
            details.append(f"Rating: {rating}")

        if details:
            response.append(
                f"- **{title}** — {' | '.join(details)}"
            )

        else:
            response.append(f"- **{title}**")

    response.append(
        "\nYou can ask me for the complete details of any movie."
    )

    return "\n".join(response)


# --------------------------------------------------
# MOVIE DATABASE DETAILS
# --------------------------------------------------

def _get_movie_details(title):
    """Retrieve movie information from PostgreSQL."""

    db = SessionLocal()

    try:
        result = get_movie_details(
            db=db,
            title=title,
        )

        if result:
            return result

        return search_movies(
            db=db,
            search_text=title,
            limit=5,
        )

    finally:
        db.close()


def _get_movie_details_by_year(title, year):
    """Find exact title/original-title matches for a specific release year."""

    db = SessionLocal()
    try:
        normalized_title = title.strip().casefold()

        matches = (
            db.query(Movie)
            .filter(
                Movie.release_year == year,
                or_(
                    func.lower(Movie.title) == normalized_title,
                    func.lower(Movie.original_title) == normalized_title,
                ),
            )
            .all()
        )

        unique_matches = {}
        for movie in matches:
            overview = (movie.overview or "").strip().casefold()

            if overview:
                key = (
                    (movie.title or "").strip().casefold(),
                    movie.release_year,
                    overview,
                )
            else:
                key = (
                    ("tmdb", movie.tmdb_id)
                    if movie.tmdb_id is not None
                    else ("row", movie.id)
                )

            existing = unique_matches.get(key)

            if existing is None or (
                (existing.data_source or "").lower() != "tmdb"
                and (movie.data_source or "").lower() == "tmdb"
            ):
                unique_matches[key] = movie

        matches = list(unique_matches.values())
        matches.sort(
            key=lambda movie: (
                (movie.data_source or "").lower() != "tmdb",
                -(movie.vote_count or 0),
                -(movie.rating or 0),
            )
        )

        if not matches:
            return None

        if len(matches) == 1:
            return serialize_movie(matches[0])

        return {
            "multiple_matches": True,
            "matches": [serialize_movie(movie) for movie in matches],
        }
    finally:
        db.close()



def _get_similar_movie_recommendations(movie_record, conversation_context, limit=10):
    """Find similar database movies using pgvector and hybrid ranking."""
    if not isinstance(movie_record, dict) or not movie_record.get("id"):
        return "I couldn't identify the original movie in the database."

    movie_id = movie_record["id"]
    movie_title = movie_record.get("title") or "the selected movie"

    db = SessionLocal()
    try:
        base_movie = db.query(Movie).filter(Movie.id == movie_id).first()

        if base_movie is None or base_movie.embedding is None:
            return f"I don't have a stored similarity embedding for **{movie_title}**."

        query_embedding = list(base_movie.embedding)
    finally:
        db.close()

    if len(query_embedding) != 384:
        return f"I can't calculate similar movies for **{movie_title}** because its embedding is invalid."

    excluded_ids = list(conversation_context.get("shown_movie_ids", []))
    excluded_ids.append(movie_id)

    excluded_titles = list(conversation_context.get("shown_movie_titles", []))
    excluded_titles.append(movie_title)

    candidate_limit = min(max(limit * 5, 30), 100)

    similar_movies = retrieve_similar_movies(
        query_embedding=query_embedding,
        limit=candidate_limit,
        exclude_movie_ids=excluded_ids,
        exclude_movie_titles=excluded_titles,
    )

    if not similar_movies:
        return f"I couldn't find any new movies similar to **{movie_title}** in the FeelFlix database."

    # Build a title-independent query from the selected movie's content.
    query_fields = (
        "overview",
        "storyline",
        "tagline",
        "genres",
        "keywords",
        "themes",
        "emotional_tone",
        "ending_type",
    )

    query_parts = [
        str(movie_record.get(field)).strip()
        for field in query_fields
        if movie_record.get(field)
    ]

    hybrid_query = " ".join(query_parts)
    hybrid_results = []

    try:
        hybrid_engine = get_hybrid_recommender()
        hybrid_results = hybrid_engine.recommend(
            query=hybrid_query,
            limit=candidate_limit,
            semantic_results=similar_movies,
            exclude_ids=excluded_ids,
            reference_movie_id=movie_id,
        )
    except Exception:
        logger.exception(
            "Hybrid ranking failed for similar movies. Using pgvector order."
        )

    # Keep only candidates retrieved using the selected movie's embedding.
    candidate_ids = {
        getattr(movie, "id", None)
        for movie in similar_movies
    }

    hybrid_results = [
        item for item in hybrid_results
        if getattr(item.get("movie"), "id", None) in candidate_ids
    ]

    if hybrid_results:
        ranked_movies = [
            {
                "movie": item["movie"],
                "score": item.get("hybrid_score"),
                "component_scores": {
                    "tfidf": item.get("tfidf_score"),
                    "knn": item.get("knn_score"),
                    "semantic": item.get("semantic_score"),
                },
            }
            for item in hybrid_results
        ]
    else:
        ranked_movies = [
            {"movie": movie, "score": None}
            for movie in similar_movies
        ]

    recommendations = prepare_ranked_recommendations(
        ranked_movies,
        limit=limit,
    )

    if not recommendations:
        return f"I couldn't find any new movies similar to **{movie_title}** in the FeelFlix database."

    response = generate_recommendation_response(
        user_query=f"Movies similar to {movie_title}",
        parsed_query={},
        recommendations=recommendations,
    )

    response = response.replace(
        "Based on your preferences, here are some movies retrieved from the FeelFlix database:",
        f"Here are movies similar to **{movie_title}**, retrieved from the FeelFlix database:",
        1,
    )

    update_recommendation_history(
        conversation_context,
        movie_ids=[
            movie.get("id")
            for movie in recommendations
            if movie.get("id") is not None
        ],
        movie_titles=[
            movie.get("title")
            for movie in recommendations
            if movie.get("title")
        ],
        movies=recommendations,
    )

    conversation_context["selected_movie"] = {
        "id": movie_id,
        "title": movie_title,
        "release_year": movie_record.get("release_year"),
    }

    return response

def _has_movie_lookup_results(result):
    """Check whether the database returned usable movie information."""

    if not result:
        return False

    if isinstance(result, dict):
        if result.get("success") is False:
            return False

        if "movie" in result:
            return isinstance(result["movie"], dict) and bool(result["movie"])

        if "movies" in result:
            return bool(result["movies"])

        if "matches" in result:
            return bool(result["matches"])

        return bool(result.get("title"))

    if isinstance(result, list):
        return bool(result)

    return False


def _generate_gemini_movie_info_fallback(user_message, requested_title):
    """Answer movie-information questions when the database has no result."""

    prompt = f"""
You are FeelFlix, a helpful movie information assistant.

The FeelFlix database could not find information about this movie.

Movie title provided by the user: {requested_title}
Original user question: {user_message}

Identify the movie even if the title contains spelling mistakes or
slightly different wording.

Answer the user's actual question with useful movie information.
You may include the corrected official title, release year, language,
director, cast, genres and storyline when relevant.

Do not invent facts. If you are uncertain about the movie's identity
or a detail, clearly say so instead of guessing.

Do not recommend other movies unless the user asks for recommendations.
Keep the answer clear and concise.
"""

    response = generate_response(prompt)

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Gemini returned an empty movie information response.")

    return (
        "I couldn't find this movie in the FeelFlix database. "
        "Here's an AI-generated answer from Gemini "
        "(not verified against the database):\n\n"
        + response.strip()
    )


def _format_single_movie(movie):
    """Format available movie fields without inventing data."""

    if not isinstance(movie, dict):
        return str(movie)

    fields = (
        ("Release year", "release_year"),
        ("Language", "language"),
        ("Original language", "original_language"),
        ("Genres", "genres"),
        ("Runtime", "runtime"),
        ("Rating", "rating"),
        ("Vote count", "vote_count"),
        ("Overview", "overview"),
        ("Storyline", "storyline"),
        ("Tagline", "tagline"),
        ("Content rating", "content_rating"),
        ("Ending type", "ending_type"),
        ("Happy ending", "is_happy_ending"),
        ("Themes", "themes"),
        ("Keywords", "keywords"),
        ("Emotional tone", "emotional_tone"),
        ("Primary emotions", "primary_emotions"),
        ("Secondary emotions", "secondary_emotions"),
        ("Streaming providers", "streaming_providers"),
        ("Director", "director"),
        ("Cast", "cast"),
        ("Trailers", "videos"),
    )

    title = (
        movie.get("title")
        or movie.get("original_title")
        or "Movie"
    )

    lines = [f"### {title}"]

    for label, field in fields:

        value = movie.get(field)

        if value is None or value == "":
            continue

        if field == "videos" and isinstance(value, list):
            trailers = []

            for video in value:
                if not isinstance(video, dict):
                    continue

                name = video.get("name") or video.get("type") or "Trailer"
                url = video.get("url")

                if url:
                    trailers.append(f"{name}: {url}")
                else:
                    trailers.append(name)

            value = "; ".join(trailers)

            if not value:
                continue

        elif isinstance(value, list):
            value = ", ".join(
                str(item) for item in value
            )

        if isinstance(value, bool):
            value = "Yes" if value else "No"

        lines.append(
            f"- **{label}:** {value}"
        )

    return "\n".join(lines)


def _get_single_movie_record(result):
    """Return one unambiguous movie record from database lookup results."""

    if isinstance(result, dict):
        if result.get("success") is False:
            return None

        if isinstance(result.get("movie"), dict):
            return result["movie"]

        if isinstance(result.get("movies"), list):
            result = result["movies"]

        elif isinstance(result.get("matches"), list):
            result = result["matches"]

        elif result.get("title"):
            return result

    if isinstance(result, list) and len(result) == 1:
        if isinstance(result[0], dict):
            return result[0]

    return None




def _get_movie_watch_providers(movie):
    """Return verified Watchmode streaming availability for a movie."""

    if not isinstance(movie, dict):
        return "I couldn't identify the movie record."

    api_key = getattr(settings, "WATCHMODE_API_KEY", "")
    if not api_key:
        return "Streaming availability lookup is not configured yet."

    region = getattr(settings, "WATCH_PROVIDER_REGION", "IN")
    title = movie.get("title") or movie.get("original_title")

    if not isinstance(title, str) or not title.strip():
        return "I couldn't identify the movie title."

    title = title.strip()
    tmdb_id = movie.get("tmdb_id")

    expected_year = movie.get("year") or movie.get("release_year")
    if not expected_year:
        release_date = movie.get("release_date")
        if isinstance(release_date, str) and len(release_date) >= 4:
            if release_date[:4].isdigit():
                expected_year = int(release_date[:4])

    def watchmode_get(path, params=None):
        url = f"https://api.watchmode.com/v1/{path}"
        if params:
            url += "?" + urlencode(params)

        request = Request(
            url,
            headers={
                "X-API-Key": api_key,
                "Accept": "application/json",
            },
        )

        with urlopen(request, timeout=12) as response:
            return json.loads(response.read().decode("utf-8"))

    def normalize_title(value):
        if not isinstance(value, str):
            return ""
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    try:
        if tmdb_id:
            search_params = {
                "search_field": "tmdb_movie_id",
                "search_value": str(tmdb_id),
            }
        else:
            search_params = {
                "search_field": "name",
                "search_value": title,
                "types": "movie",
            }

        search_result = watchmode_get("search/", search_params)

        if not isinstance(search_result, dict):
            return "I couldn't verify streaming availability right now."

        candidates = search_result.get("title_results", [])
        if not isinstance(candidates, list):
            candidates = []

        if tmdb_id:
            matches = [
                item for item in candidates
                if isinstance(item, dict)
                and str(item.get("tmdb_id")) == str(tmdb_id)
                and item.get("tmdb_type") == "movie"
                and item.get("type") == "movie"
                and (
                    not expected_year
                    or str(item.get("year") or "") == str(expected_year)
                )
            ]
        else:
            normalized_title = normalize_title(title)

            matches = [
                item for item in candidates
                if isinstance(item, dict)
                and item.get("type") == "movie"
                and normalize_title(
                    item.get("name") or item.get("title")
                ) == normalized_title
                and (
                    not expected_year
                    or str(item.get("year") or "") == str(expected_year)
                )
            ]

        # Never choose arbitrarily between multiple exact matches.
        if len(matches) != 1:
            if len(matches) > 1:
                return (
                    f"I found multiple possible Watchmode matches for "
                    f"**{title}**. Please provide the release year so I "
                    "can verify the correct movie."
                )

            return (
                f"I couldn't find a verified Watchmode match for "
                f"**{title}** ({expected_year or 'year unknown'}). "
                "I don't want to guess its streaming platforms."
            )

        watchmode_id = matches[0].get("id")

        if not watchmode_id:
            return f"I couldn't verify streaming information for **{title}**."

        sources = watchmode_get(
            f"title/{watchmode_id}/sources/",
            {"regions": region},
        )

        if not isinstance(sources, list):
            return "I couldn't verify streaming availability right now."

    except Exception:
        logger.exception(
            "Watchmode provider lookup failed for %s",
            title,
        )
        return "I couldn't check streaming availability right now."

    categories = {
        "sub": "Subscription",
        "rent": "Rent",
        "buy": "Buy",
        "free": "Free / Ad-supported",
        "tve": "TV Channel App",
    }

    lines = [
        f"### Where to watch {title}",
        f"**Region:** {region}",
    ]

    valid_sources = [
        item for item in sources
        if isinstance(item, dict)
        and item.get("name")
        and item.get("type") in categories
        and item.get("region") in (None, region)
    ]

    if not valid_sources:
        lines.append(
            "Watchmode currently has no provider listings for this "
            "title in this region. This does not prove that the movie "
            "is unavailable on every streaming service."
        )
    else:
        for source_type, label in categories.items():
            entries = [
                item for item in valid_sources
                if item.get("type") == source_type
            ]

            if not entries:
                continue

            lines.append(f"\n**{label}:**")

            for item in entries:
                name = item["name"]
                details = []

                if item.get("format"):
                    details.append(str(item["format"]))

                if item.get("price") is not None:
                    details.append(f"Price: {item['price']}")

                if item.get("seasons") and item["seasons"] > 0:
                    details.append(f"{item['seasons']} season(s)")

                suffix = f" ({', '.join(details)})" if details else ""
                lines.append(f"- {name}{suffix}")

                web_url = item.get("web_url")
                if (
                    isinstance(web_url, str)
                    and web_url.startswith("https://")
                ):
                    lines.append(f"  - [Open on {name}]({web_url})")

    lines.append(
        "**Source:** Watchmode. Availability can change; "
        "confirm on the streaming service."
    )
    lines.append(
        f"**Checked at (UTC):** "
        f"{datetime.now(timezone.utc).isoformat()}"
    )

    return "\n".join(lines)



def _get_movie_trailers(movie):
    """Return verified TMDB trailer and teaser links."""
    if not isinstance(movie, dict):
        return "I couldn't identify the movie."

    enriched = _enrich_movie_with_tmdb(movie)
    title = enriched.get("title") or "This movie"
    videos = enriched.get("videos", [])

    if not isinstance(videos, list):
        videos = []

    links = []
    for video in videos:
        if not isinstance(video, dict):
            continue
        url = video.get("url")
        video_type = video.get("type", "Trailer")
        name = video.get("name") or video_type
        if url and video_type in ("Trailer", "Teaser"):
            links.append(f"- **{name}:** {url}")

    if not links:
        return f"I couldn't find an available trailer or teaser for **{title}**."

    return f"### Trailers and teasers for {title}\n" + "\n".join(links)

def _enrich_movie_with_tmdb(movie):
    """Add verified supplementary TMDB details to a database movie."""

    if not isinstance(movie, dict):
        return movie

    tmdb_id = movie.get("tmdb_id")

    if not tmdb_id:
        return movie

    try:
        tmdb_details = tmdb_service.get_complete_movie_details(
            tmdb_id
        )

        if not isinstance(tmdb_details, dict):
            return movie

        if str(tmdb_details.get("tmdb_id")) != str(tmdb_id):
            logger.warning(
                "TMDB ID mismatch for movie: %s",
                movie.get("title"),
            )
            return movie

        enriched_movie = dict(movie)

        # Add supplementary information only.
        for field in ("director", "cast", "videos"):
            value = tmdb_details.get(field)

            if value:
                enriched_movie[field] = value

        enriched_movie["tmdb_source"] = "TMDB"

        return enriched_movie

    except Exception:
        logger.exception(
            "TMDB enrichment failed for movie: %s",
            movie.get("title"),
        )
        return movie


def _generate_empty_recommendation_response(user_message, parsed_query):
    """Explain empty database results conversationally without inventing movies."""

    preferences = json.dumps(
        parsed_query if isinstance(parsed_query, dict) else {},
        ensure_ascii=False,
        default=str,
    )

    prompt = f"""
You are FeelFlix, a helpful and empathetic movie recommendation assistant.

The user's request was processed by the FeelFlix PostgreSQL recommendation
pipeline, but the database returned zero matching movies.

USER'S ORIGINAL REQUEST:
{user_message}

PARSED USER PREFERENCES:
{preferences}

Your task is to respond naturally and help the conversation continue.

STRICT RULES:
- Do not invent, name, or recommend any movie.
- Do not claim that a movie exists in the FeelFlix database.
- Do not pretend recommendations were found.
- Acknowledge the user's actual mood and emotional requirements.
- Briefly explain that no suitable database matches were found.
- Identify the most restrictive or potentially conflicting preferences,
  if they can reasonably be identified.
- Ask one useful, specific clarification question.
- Where appropriate, suggest relaxing one preference while preserving
  the user's main emotional intention.
- Do not ask the user to abandon important safety or content restrictions.
- Be warm, concise, natural and conversational.
- Do not expose internal implementation details.

Respond directly to the user.
"""

    try:
        response = generate_response(prompt)

        if not isinstance(response, str) or not response.strip():
            raise ValueError("Gemini returned an empty recovery response.")

        return response.strip()

    except Exception:
        logger.exception("Gemini empty-recommendation response failed.")

        return (
            "I couldn't find a suitable match in the FeelFlix database "
            "for all your preferences. Which requirement would you be "
            "most comfortable relaxing while keeping your main mood "
            "and viewing experience intact?"
        )


def _generate_gemini_movie_explanation(user_message, requested_title, movie):
    """Explain a movie using PostgreSQL and verified TMDB information."""

    movie = _enrich_movie_with_tmdb(movie)
    database_details = _format_single_movie(movie)

    prompt = f"""
You are FeelFlix, a helpful movie explanation assistant.

The following information comes from two sources:

1. FeelFlix PostgreSQL: authoritative source for its stored movie record.
2. TMDB: supplementary source for director, cast and trailer information.

Use only the supplied information. Do not treat missing information
as confirmed facts.

MOVIE INFORMATION:
{database_details}

USER'S ORIGINAL QUESTION:
{user_message}

Explain the movie in natural, clear, engaging language.

Instructions:
- Treat supplied PostgreSQL information as the primary source.
- Use TMDB information only as supplementary information.
- Do not claim TMDB or Gemini information came from PostgreSQL.
- You may explain themes and emotional aspects supported by the
  available information.
- If the user asks for a detail that is missing from PostgreSQL
  and TMDB, you may answer using your general movie knowledge.
- Clearly identify such information as AI-generated and not
  verified against the FeelFlix database.
- Do not invent facts. If you are uncertain, clearly say so.
- Never replace or contradict information supplied by PostgreSQL.
- Answer the user's actual question.
- Do not recommend other movies unless requested.
- Do not simply repeat the database fields as a list.
- Keep the explanation useful and conversational.
"""

    try:
        response = generate_response(prompt)

        if not isinstance(response, str) or not response.strip():
            raise ValueError("Gemini returned an empty movie explanation.")

        return response.strip()

    except Exception:
        logger.exception(
            "Gemini movie explanation failed for: %s",
            requested_title,
        )

        return (
            f"I found **{requested_title}** in the FeelFlix database, "
            "but couldn't generate its explanation right now. "
            "Here are the available database details instead:\n\n"
            f"{database_details}"
        )


def _format_movie_details_response(result, requested_title):
    """Format movie lookup results into a readable response."""

    if not result:
        return (
            f"I couldn't find **{requested_title}** in the FeelFlix "
            "database. Please check the title or try another movie."
        )

    if isinstance(result, dict):

        if result.get("success") is False:
            return (
                f"I couldn't find **{requested_title}** "
                "in the FeelFlix database."
            )

        if isinstance(result.get("movie"), dict):
            return _format_single_movie(
                result["movie"]
            )

        if isinstance(result.get("movies"), list):
            result = result["movies"]

        elif isinstance(result.get("matches"), list):
            result = result["matches"]

        elif "title" in result:
            return _format_single_movie(result)

        else:
            return (
                f"I found a result for **{requested_title}**, "
                "but couldn't format its movie details."
            )

    if isinstance(result, list):

        if not result:
            return (
                f"I couldn't find **{requested_title}** "
                "in the FeelFlix database."
            )

        if len(result) == 1:
            return _format_single_movie(result[0])

        response = [
            f"I found multiple movies matching **{requested_title}**:"
        ]

        for movie in result[:5]:

            if isinstance(movie, dict):

                title = movie.get(
                    "title",
                    "Unknown title",
                )

                year = movie.get("release_year")

                if year:
                    response.append(
                        f"- **{title}** ({year})"
                    )

                else:
                    response.append(
                        f"- **{title}**"
                    )

        response.append(
            "\nTell me which one you'd like to know more about."
        )

        return "\n".join(response)

    return str(result)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def _merge_selected_filters(
    parsed_query,
    selected_filters,
    user_message,
):
    """Combine sidebar filters with latest explicit chat preferences."""

    if not isinstance(parsed_query, dict):
        parsed_query = {}
    else:
        parsed_query = dict(parsed_query)

    if not isinstance(selected_filters, dict):
        selected_filters = {}

    supported_fields = {
        "language",
        "genres",
        "release_year",
        "min_year",
        "max_year",
        "min_runtime",
        "max_runtime",
        "min_rating",
        "max_rating",
        "ending_preference",
        "desired_emotions",
        "desired_experiences",
        "current_emotion",
        "current_emotions",
        "avoid",
        "content_rating",
        "themes",
        "keywords",
        "streaming_providers",
        "is_happy_ending",
    }

    def has_filter_value(value):
        if value is None or value == "":
            return False

        if isinstance(value, (list, tuple, set, dict)) and not value:
            return False

        return True

    # Sidebar selections provide defaults.
    for field in supported_fields:

        value = selected_filters.get(field)

        if not has_filter_value(value):
            continue

        if field == "ending_preference" and str(value).lower() == "any":
            continue

        parsed_query[field] = value

    # Latest explicit extraction overrides sidebar defaults.
    latest = parsed_query.get("latest_extraction", {})

    if not isinstance(latest, dict):
        latest = {}

    for field in supported_fields:

        value = latest.get(field)

        if not has_filter_value(value):
            continue

        if field == "ending_preference" and str(value).lower() == "any":
            continue

        parsed_query[field] = value

    # Explicit language detection.
    message_language = detect_language(user_message)

    if message_language:
        parsed_query["language"] = message_language

    parsed_query["selected_filters"] = dict(selected_filters)

    return parsed_query


def _get_extraction(parsed_query):
    """Get extracted information from the parsed query."""

    if not isinstance(parsed_query, dict):
        return {}

    extraction = parsed_query.get(
        "raw_extraction",
        {},
    )

    if isinstance(extraction, dict):
        return extraction

    return {}


def _needs_clarification(parsed_query):
    """Check whether the parser requires clarification."""

    if not isinstance(parsed_query, dict):
        return False

    extraction = _get_extraction(parsed_query)

    return bool(
        parsed_query.get("needs_clarification")
        or extraction.get("clarification_needed")
    )


def _get_clarification_question(parsed_query):
    """Retrieve the clarification question."""

    extraction = _get_extraction(parsed_query)

    return (
        parsed_query.get("clarification_question")
        or extraction.get("clarification_question")
        or "Could you tell me a little more about the kind of movie experience you want?"
    )


def _should_generate_recommendations(parsed_query):
    """Determine whether the user is requesting recommendations."""

    if not isinstance(parsed_query, dict):
        return False

    intent = str(
        parsed_query.get("intent", "")
    ).strip().lower()

    request_type = str(
        parsed_query.get("request_type", "")
    ).strip().lower()

    return (
        intent in RECOMMENDATION_INTENTS
        or request_type in {
            "recommendation",
            "movie_recommendation",
            "emotion_based_recommendation",
        }
    )


# --------------------------------------------------
# GENERAL CONVERSATION PROMPT
# --------------------------------------------------

def _build_response_prompt(
    user_message,
    parsed_query,
    conversation_context,
):
    """Build a Gemini prompt for general conversation."""

    extraction = _get_extraction(parsed_query)

    summary = get_conversation_summary(
        conversation_context
    )

    history = conversation_context.get(
        "conversation_history",
        [],
    )

    if not isinstance(history, list):
        history = []

    recent_history = history[-11:]

    # The current message is already included separately below.
    if (
        recent_history
        and isinstance(recent_history[-1], dict)
        and recent_history[-1].get("role") == "user"
        and recent_history[-1].get("message") == user_message
    ):
        recent_history = recent_history[:-1]

    recent_history = recent_history[-10:]

    conversation_messages = "\n".join(
        f"{message.get('role', 'unknown')}: "
        f"{message.get('message', '')}"
        for message in recent_history
        if isinstance(message, dict)
    )

    return f"""
You are FeelFlix, a friendly, intelligent and emotionally aware AI
conversation companion with specialized movie recommendation capabilities.

YOUR TWO MAIN CAPABILITIES:

1. NATURAL CONVERSATION

You can have genuine conversations beyond movies.

You can:
- Respond naturally to greetings, thanks and casual messages.
- Discuss everyday topics and answer general questions.
- Tell jokes, share light-hearted conversation and play word games.
- Offer encouragement and motivation when requested.
- Listen empathetically when users share feelings or experiences.
- Discuss ideas, hobbies, interests and everyday situations.
- Ask relevant follow-up questions and maintain conversational flow.

Do not redirect every conversation toward movies.
If someone wants to talk, talk naturally with them.

2. MOVIE INTELLIGENCE

You can help with:
- Movie recommendations and discovery.
- Movie information, stories and themes.
- Genres, languages and movie comparisons.
- Understanding emotional movie preferences.
- Discussing movies and previous recommendations.

IMPORTANT RULES:

1. Understand the actual intention behind each message.
2. Use the recent conversation and remembered context to understand follow-ups.
3. Keep current emotions separate from desired movie experiences.
4. Be warm, natural, respectful and concise.
5. Avoid robotic, repetitive or unnecessarily formal responses.
6. Do not ask unnecessary clarification questions.
7. Never invent database-backed movie recommendations or claim that
   a movie exists in the user's database without evidence.
8. Actual movie recommendations must come from the existing database
   and recommendation pipeline.
9. Never pretend to have searched the database or performed an action
   that was not actually performed.
10. When answering general questions, be helpful and honest.
11. When users share emotional difficulties, respond with empathy
    without judging or making unrealistic promises.
12. Never claim that a movie will definitely change someone's mood.
13. If reliable movie information is unavailable, say so honestly.
14. Stay consistent with FeelFlix's friendly conversational personality.

CURRENT USER MESSAGE:
{user_message}

EXTRACTED USER INFORMATION:
{extraction}

REMEMBERED CONVERSATION:
{summary}

RECENT CONVERSATION:
{conversation_messages}

Write a helpful and natural response.
"""


# --------------------------------------------------
# FALLBACK RESPONSE
# --------------------------------------------------

def _generate_fallback_response(
    parsed_query,
    conversation_context,
):
    """Provide a response if Gemini is temporarily unavailable."""

    if _needs_clarification(parsed_query):
        return _get_clarification_question(parsed_query)

    if not isinstance(conversation_context, dict):
        conversation_context = {}

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    current_emotions = parsed_query.get(
        "current_emotions",
        [],
    )

    if not current_emotions:
        current_emotions = conversation_context.get(
            "current_emotions",
            [],
        )

    if not current_emotions:
        current_mood = conversation_context.get(
            "current_mood"
        )

        if current_mood:
            current_emotions = [current_mood]

    if isinstance(current_emotions, str):
        current_emotions = [current_emotions]

    desired = parsed_query.get(
        "desired_experiences",
        [],
    )

    if not desired:
        desired = conversation_context.get(
            "desired_experiences",
            [],
        )

    if not desired:
        desired = conversation_context.get(
            "desired_experience",
            [],
        )

    if isinstance(desired, str):
        desired = [desired]

    if desired:

        experience = ", ".join(
            str(item) for item in desired
        )

        return (
            f"I understand. You're looking for a {experience} "
            "movie experience. I'll use your preferences to "
            "find matching movies."
        )

    if current_emotions:

        emotions = ", ".join(
            str(item) for item in current_emotions
        )

        return (
            f"I understand that you're feeling {emotions}. "
            "What kind of movie experience would you like right now?"
        )

    return (
        "I'm here to help with movie recommendations, "
        "movie information and questions about films. "
        "What would you like to explore?"
    )


# --------------------------------------------------
# RECOMMENDATION PROCESSING
# --------------------------------------------------

def _process_recommendation_request(
    user_message,
    parsed_query,
    conversation_context=None,
    limit=10,
):
    """Retrieve, filter, rank and explain recommendations."""

    # Default count
    requested_limit = (
        limit if isinstance(limit, int) and not isinstance(limit, bool)
        and 1 <= limit <= 100 else 10
    )

    # First, check whether the parser already extracted a count.
    if isinstance(parsed_query, dict):
        for key in (
            "requested_count",
            "result_count",
            "number_of_movies",
            "limit",
        ):
            value = parsed_query.get(key)

            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and 1 <= value <= 100
            ):
                requested_limit = value
                break

    # Also detect counts directly from natural-language messages.
    if isinstance(user_message, str):
        count_patterns = (
            r"\b(\d{1,3})\s*(?:movies?|films?|recommendations?)\b",
            r"\b(?:top|best|give me|show me|recommend)\s+(\d{1,3})\b",
        )

        for pattern in count_patterns:
            match = re.search(pattern, user_message, re.IGNORECASE)

            if match:
                number = int(match.group(1))

                if 1 <= number <= 100:
                    requested_limit = number
                    break

    if not isinstance(conversation_context, dict):
        conversation_context = create_conversation_context()

    # Retrieve the IDs and titles already shown in this search session.
    excluded_ids = conversation_context.get(
        "shown_movie_ids", []
    )

    excluded_titles = conversation_context.get(
        "shown_movie_titles", []
    )

    logger.info(
        "CHAT_HISTORY_EXCLUSION shown_ids=%s shown_titles=%s recent_titles=%s",
        len(excluded_ids),
        len(excluded_titles),
        excluded_titles[-10:],
    )

    recommendation_result = get_recommendations(
        user_query=user_message,
        parsed_query=parsed_query,
        limit=requested_limit,
        retrieval_limit=150,
        exclude_movie_ids=excluded_ids,
        exclude_movie_titles=excluded_titles,
    )

    if not isinstance(recommendation_result, dict):
        raise RuntimeError(
            "Recommendation service returned an invalid result."
        )

    # Only a successfully completed database pipeline may use fallback.
    if recommendation_result.get("success") is not True:
        raise RuntimeError(
            "Recommendation pipeline did not complete successfully."
        )

    recommendations = recommendation_result.get(
        "recommendations",
        [],
    )

    if not isinstance(recommendations, list):
        raise RuntimeError(
            "Recommendation pipeline returned an invalid movie list."
        )

    logger.info(
        "Requested %s recommendations; retrieved %s.",
        requested_limit,
        len(recommendations),
    )

    if not recommendations:
        logger.info(
            "Database pipeline succeeded but returned no recommendations."
        )
        explanation = _generate_empty_recommendation_response(
            user_message=user_message,
            parsed_query=parsed_query,
        )
    else:
        explanation = generate_recommendation_response(
            user_query=user_message,
            parsed_query=parsed_query,
            recommendations=recommendations,
        )

    if not isinstance(explanation, str) or not explanation.strip():
        explanation = (
            "I found movies matching your request. "
            "Here are your recommendations."
        )

    # Save the movies actually returned to the conversation history.
    if recommendations:
        movie_ids = [
            movie.get("id")
            for movie in recommendations
            if isinstance(movie, dict) and movie.get("id") is not None
        ]

        movie_titles = [
            movie.get("title")
            for movie in recommendations
            if isinstance(movie, dict) and movie.get("title")
        ]

        conversation_context = update_recommendation_history(
            context=conversation_context,
            movie_ids=movie_ids,
            movie_titles=movie_titles,
            movies=recommendations,
        )

    return {
        "recommendation_result": recommendation_result,
        "recommendations": recommendations,
        "response": explanation.strip(),
        "conversation_context": conversation_context,
    }


# MAIN CHATBOT CONTROLLER
# --------------------------------------------------

def _is_mood_direction_confirmation(user_message, conversation_context):
    """Recognize a short affirmative reply to the mood-direction question."""

    if not isinstance(user_message, str) or not isinstance(conversation_context, dict):
        return False

    history = conversation_context.get("conversation_history", [])
    if not isinstance(history, list):
        return False

    previous_assistant_message = ""
    for item in reversed(history):
        if isinstance(item, dict) and item.get("role") == "assistant":
            previous_assistant_message = str(item.get("message") or "")
            break

    previous = previous_assistant_message.lower()

    asked_about_mood_direction = (
        re.search(r"\bmatch(?:es)?\b.{0,100}\bmood\b", previous)
        and re.search(r"\bshift\b|\bdifferent feeling\b|\btakes your mind off\b", previous)
    )
    if not asked_about_mood_direction:
        return False

    reply = re.sub(r"(.)\1{2,}", r"\1\1", user_message.lower()).strip()
    if re.search(r"\b(no|not|don't|do not|rather|instead)\b", reply):
        return False

    affirmative = re.search(
        r"\b(yes|yeah|yep|yup|yaa|sure|okay|ok|please|plz|go ahead)\b",
        reply,
    )
    explicit_request = re.search(r"\b(suggest|recommend|show me)\b", reply)

    return bool(affirmative or explicit_request)


def _resolve_pending_clarification(user_message, pending_question):
    """Resolve movie-title-versus-mood clarification without guessing."""

    title_match = re.search(
        r"""movie titled ['"]([^'"]+)['"]""",
        pending_question or "",
        flags=re.IGNORECASE,
    )

    if not title_match:
        return None

    original_term = title_match.group(1).strip()
    reply = user_message.lower().strip(" .!?")

    # Check mood intent first to avoid misclassifying "movie recommendations".
    mood_patterns = (
        r"\b(mood|feeling|emotion|recommendations?|suggestions?)\b",
        r"\bmake me feel\b",
        r"\bbased on (the )?(feeling|mood|emotion)\b",
    )

    title_patterns = (
        r"\b(actual film|actual movie|movie itself|film itself)\b",
        r"\b(the movie|the film|the title|movie title)\b",
        r"\bi mean (the )?(movie|film)\b",
    )

    if any(re.search(pattern, reply) for pattern in mood_patterns):
        return f"Recommend movies that make me feel {original_term}"

    if any(re.search(pattern, reply) for pattern in title_patterns):
        return f"Tell me about {original_term}"

    return None


@log_chat_duration
def process_chat_message(
    user_message,
    conversation_context=None,
    selected_filters=None,
    limit=10,
    on_stream_chunk=None,
):
    """Process a user message through the FeelFlix chatbot."""

    # STEP 1: VALIDATE USER MESSAGE

    if (
        not isinstance(user_message, str)
        or not user_message.strip()
    ):

        message = "Please enter a message so I can help you."

        return {
            "success": False,
            "response": message,
            "message": message,
            "parsed_query": {},
            "recommendations": [],
            "recommendation_result": None,
            "database_result": None,
            "movie_result": None,
            "conversation_context": (
                conversation_context
                if conversation_context is not None
                else create_conversation_context()
            ),
        }

    user_message = user_message.strip()

    # STEP 2: CREATE OR REUSE CONVERSATION CONTEXT

    if conversation_context is None:
        conversation_context = create_conversation_context()

    # Resolve only movie-title-versus-mood clarifications.
    pending_question = (
        conversation_context.get("pending_clarification")
        if isinstance(conversation_context, dict)
        else None
    )

    is_title_mood_question = bool(
        pending_question
        and re.search(
            r"""movie titled ['"]([^'"]+)['"]""",
            pending_question,
            flags=re.IGNORECASE,
        )
    )

    if is_title_mood_question:
        resolved_message = _resolve_pending_clarification(
            user_message,
            pending_question,
        )

        if resolved_message:
            user_message = resolved_message
            conversation_context["pending_clarification"] = None
            conversation_context["last_assistant_question"] = None
        else:
            # Do not guess when the user's answer is unclear.
            assistant_response = pending_question
            add_user_message(conversation_context, user_message)
            add_assistant_message(conversation_context, assistant_response)

            return {
                "success": True,
                "response": assistant_response,
                "message": assistant_response,
                "parsed_query": {},
                "recommendations": [],
                "recommendation_result": None,
                "database_result": None,
                "movie_result": None,
                "conversation_context": conversation_context,
                "conversation_summary": get_conversation_summary(
                    conversation_context
                ),
            }

    recommendations = []
    recommendation_result = None
    database_result = None
    movie_result = None
    parsed_query = {}

    movie_title = None
    movie_year = None
    assistant_response = ""

    # STEP 3: HANDLE DATABASE STATISTICS

    if _is_statistics_request(user_message):

        conversation_context = add_user_message(
            conversation_context,
            user_message,
        )

        try:
            logger.info(
                "Processing database statistics request."
            )

            database_result = _get_database_statistics()

            assistant_response = _format_statistics_response(
                database_result
            )

        except Exception:
            logger.exception(
                "Database statistics request failed."
            )

            assistant_response = (
                "I'm unable to retrieve the database statistics "
                "right now. Please try again."
            )

    # STEP 4: HANDLE MOVIE DETAILS

    else:

        # Comparison requests must reach the query parser with all titles intact.
        is_comparison_request = _is_movie_comparison_request(user_message)

        if not is_comparison_request:
            movie_title = _resolve_movie_reference(
                user_message,
                conversation_context,
            )

            if not movie_title:
                if _is_watch_provider_request(user_message):
                    movie_title, movie_year = (
                        _extract_watch_provider_movie_details(user_message)
                    )

                if not movie_title:
                    movie_title = _extract_movie_title(user_message)

        if _is_similar_movies_request(user_message):
            conversation_context = add_user_message(
                conversation_context,
                user_message,
            )

            try:
                similar_title = _extract_similar_movie_title(user_message)

                if similar_title:
                    movie_result = _get_movie_details(similar_title)
                    base_movie = _get_single_movie_record(movie_result)
                else:
                    base_movie = conversation_context.get("selected_movie")

                if base_movie and base_movie.get("id"):
                    conversation_context["selected_movie"] = {
                        "id": base_movie.get("id"),
                        "title": base_movie.get("title"),
                        "release_year": base_movie.get("release_year"),
                    }

                    assistant_response = _get_similar_movie_recommendations(
                        base_movie,
                        conversation_context,
                        limit=limit,
                    )
                elif similar_title:
                    assistant_response = _format_movie_details_response(
                        movie_result,
                        similar_title,
                    )
                else:
                    assistant_response = (
                        "Which movie would you like me to find similar movies to?"
                    )

            except Exception:
                logger.exception("Similar-movie recommendation failed.")
                assistant_response = (
                    "I couldn't retrieve similar movies right now. Please try again."
                )

        elif _is_trailer_request(user_message) and not movie_title:
            conversation_context = add_user_message(
                conversation_context,
                user_message,
            )
            assistant_response = (
                "Which movie would you like the trailer for?"
            )

        elif _is_watch_provider_request(user_message) and not movie_title:
            conversation_context = add_user_message(
                conversation_context,
                user_message,
            )
            assistant_response = (
                "Which movie would you like me to check streaming "
                "availability for?"
            )

        elif movie_title:

            conversation_context = add_user_message(
                conversation_context,
                user_message,
            )

            try:
                logger.info(
                    "Processing database movie information request: %s",
                    movie_title,
                )

                if _is_watch_provider_request(user_message) and movie_year:
                    movie_result = _get_movie_details_by_year(
                        movie_title,
                        movie_year,
                    )
                else:
                    movie_result = _get_movie_details(movie_title)

                single_movie = _get_single_movie_record(movie_result)

                if single_movie:
                    conversation_context["selected_movie"] = {
                        "id": single_movie.get("id"),
                        "title": single_movie.get("title"),
                        "release_year": single_movie.get("release_year"),
                    }
                    conversation_context["updated_at"] = (
                        datetime.now().isoformat()
                    )

                    if _is_trailer_request(user_message):
                        assistant_response = _get_movie_trailers(
                            single_movie
                        )
                    elif _is_watch_provider_request(user_message):
                        assistant_response = _get_movie_watch_providers(
                            single_movie
                        )
                    else:
                        assistant_response = _generate_gemini_movie_explanation(
                            user_message=user_message,
                            requested_title=movie_title,
                            movie=single_movie,
                        )
                else:
                    if _is_watch_provider_request(user_message):
                        if isinstance(movie_result, dict) and movie_result.get("multiple_matches"):
                            candidates = movie_result.get("matches", [])
                            lines = [
                                f"I found multiple matches for **{movie_title}**"
                                + (f" ({movie_year})" if movie_year else "")
                                + ". Which one do you mean?"
                            ]
                            for candidate in candidates[:5]:
                                lines.append(
                                    f"- **{candidate.get('title', 'Unknown title')}** "
                                    f"({candidate.get('release_year', 'Year unknown')})"
                                )
                            assistant_response = "\n".join(lines)
                        else:
                            assistant_response = _get_movie_watch_providers({
                                "title": movie_title,
                                "year": movie_year,
                            })
                    else:
                        assistant_response = _format_movie_details_response(
                            movie_result,
                            movie_title,
                        )

            except Exception:
                logger.exception(
                    "Database movie information request failed."
                )

                assistant_response = (
                    "I'm unable to retrieve information about this movie "
                    "right now. Please try again."
                )

    # STEP 5: PARSE ALL OTHER MESSAGES

    should_parse_query = (
        not _is_statistics_request(user_message)
        and not _is_watch_provider_request(user_message)
        and not _is_trailer_request(user_message)
        and not _is_similar_movies_request(user_message)
        and not movie_title
    )

    if should_parse_query:

        try:
            parsed_query = parse_user_query(
                user_message,
                conversation_context=conversation_context,
            )

        except Exception:
            logger.exception(
                "User query parsing failed."
            )

            message = (
                "I'm having trouble understanding that message. "
                "Could you please try again?"
            )

            return {
                "success": False,
                "response": message,
                "message": message,
                "parsed_query": {},
                "recommendations": [],
                "recommendation_result": None,
                "database_result": None,
                "movie_result": None,
                "conversation_context": conversation_context,
            }

        if not isinstance(parsed_query, dict):
            parsed_query = {}

        # A short affirmative answer to the mood-direction question means:
        # recommend movies matching the current mood unless the user chose
        # a different target mood explicitly.
        if _is_mood_direction_confirmation(
            user_message,
            conversation_context,
        ):
            current_emotions = conversation_context.get("current_emotions", [])
            if isinstance(current_emotions, str):
                current_emotions = [current_emotions]

            if not current_emotions:
                current_mood = conversation_context.get("current_mood")
                if current_mood:
                    current_emotions = [current_mood]

            parsed_query.update({
                "intent": "emotion_based_recommendation",
                "request_type": "emotion_based",
                "needs_clarification": False,
                "clarification_needed": False,
                "desired_emotions": [],
                "desired_experiences": [],
            })

            if current_emotions:
                parsed_query["current_emotions"] = list(current_emotions)
                parsed_query["current_emotion"] = (
                    conversation_context.get("current_emotion")
                    or current_emotions[0]
                )

            logger.info(
                "Mood confirmation detected; recommending for current emotions: %s",
                current_emotions,
            )

        # STEP 5A: MERGE SIDEBAR FILTERS

        parsed_query = _merge_selected_filters(
            parsed_query=parsed_query,
            selected_filters=selected_filters or {},
            user_message=user_message,
        )

        # STEP 6: UPDATE CONVERSATION CONTEXT

        conversation_context = update_conversation_context(
            context=conversation_context,
            parsed_query=parsed_query,
            user_message=user_message,
        )

        route = resolve_route(
            user_message=user_message,
            parsed_query=parsed_query,
            movie_title=movie_title,
            is_statistics=_is_statistics_request(user_message),
            is_watch_provider=_is_watch_provider_request(user_message),
            is_movie_search=_is_movie_search_request(user_message),
        )

        logger.info(
            "Assistant route selected: %s",
            route["handler"],
        )

        # STEP 7: HANDLE MOVIE COMPARISON

        if route["handler"] == "movie_comparison":

            comparison_titles = parsed_query.get("movie_titles", [])

            if not isinstance(comparison_titles, list):
                comparison_titles = []

            comparison_titles = [
                title.strip()
                for title in comparison_titles
                if isinstance(title, str) and title.strip()
            ][:5]

            if len(comparison_titles) < 2:
                assistant_response = (
                    "Which two movies would you like me to compare? "
                    "Please share their titles."
                )

            else:
                try:
                    comparison_result = _compare_movies_in_database(
                        comparison_titles
                    )

                    assistant_response = (
                        _format_movie_comparison_results(
                            comparison_result
                        )
                    )

                    database_result = comparison_result

                except Exception:
                    logger.exception("Movie comparison failed.")

                    assistant_response = (
                        "I'm unable to compare those movies right now. "
                        "Please try again."
                    )

        # STEP 8: HANDLE ORDINARY DATABASE SEARCH

        elif route["handler"] == "movie_search":

            try:
                search_text = (
                    _extract_search_text(user_message)
                    or user_message
                )

                database_result = _search_movie_database(
                    search_text
                )

                assistant_response = _format_movie_search_results(
                    database_result,
                    search_text,
                )

                logger.info(
                    "Database search returned %s movies.",
                    len(database_result),
                )

            except Exception:
                logger.exception("Database movie search failed.")

                assistant_response = (
                    "I'm unable to search the movie database right now. "
                    "Please try again."
                )

        # STEP 8: HANDLE CLARIFICATION

        elif route["handler"] == "clarification":

            assistant_response = _get_clarification_question(
                parsed_query
            )

        # STEP 8: HANDLE MOVIE RECOMMENDATIONS

        elif route["handler"] == "recommendations":

            try:
                logger.info(
                    "Processing movie recommendation/search request."
                )

                result = _process_recommendation_request(
                    user_message=user_message,
                    parsed_query=parsed_query,
                    conversation_context=conversation_context,
                    limit=limit,
                )

                conversation_context = result.get(
                    "conversation_context",
                    conversation_context,
                )

                recommendation_result = result.get(
                    "recommendation_result"
                )

                recommendations = result.get(
                    "recommendations",
                    [],
                )

                assistant_response = result.get(
                    "response",
                    "I couldn't generate a recommendation response.",
                )

                logger.info(
                    "Chatbot generated %s recommendations.",
                    len(recommendations),
                )

            except Exception:
                logger.exception(
                    "Movie recommendation processing failed."
                )

                assistant_response = (
                    "I'm having trouble finding suitable movies "
                    "right now. Please try again in a moment."
                )

        # STEP 9: HANDLE GENERAL CONVERSATION

        else:

            try:
                prompt = _build_response_prompt(
                    user_message=user_message,
                    parsed_query=parsed_query,
                    conversation_context=conversation_context,
                )

                if callable(on_stream_chunk):
                    response_parts = []

                    for chunk in stream_response(prompt):
                        response_parts.append(chunk)
                        on_stream_chunk(chunk)

                    assistant_response = "".join(response_parts)

                else:
                    assistant_response = generate_response(prompt)

                if (
                    not isinstance(assistant_response, str)
                    or not assistant_response.strip()
                ):
                    raise ValueError(
                        "Gemini returned an empty response."
                    )

                assistant_response = assistant_response.strip()

            except Exception:
                logger.exception(
                    "General conversation response generation failed."
                )

                assistant_response = _generate_fallback_response(
                    parsed_query,
                    conversation_context,
                )

    # STEP 10: SAVE ASSISTANT RESPONSE

    conversation_context = add_assistant_message(
        conversation_context,
        assistant_response,
    )

    # STEP 11: RETURN RESPONSE TO FRONTEND

    return {
        "success": True,
        "response": assistant_response,
        "message": assistant_response,
        "parsed_query": parsed_query,
        "recommendations": recommendations,
        "recommendation_result": recommendation_result,
        "database_result": database_result,
        "movie_result": movie_result,
        "conversation_context": conversation_context,
        "conversation_summary": get_conversation_summary(
            conversation_context
        ),
    }


# --------------------------------------------------
# RESET CHAT
# --------------------------------------------------

def reset_chat():
    """Start a fresh FeelFlix conversation."""

    return create_conversation_context()
