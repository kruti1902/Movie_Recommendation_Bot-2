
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

import logging
import re
import time
from functools import wraps

from app.chatbot.query_parser import (
    parse_user_query,
    detect_language,
)

from app.chatbot.conversation_context import (
    create_conversation_context,
    update_conversation_context,
    add_assistant_message,
    add_user_message,
    get_conversation_summary,
    update_recommendation_history,
    select_recommended_movie,
)

from app.llm import generate_response
from app.db import SessionLocal

from app.services.recommendation_service import (
    get_recommendations,
)

from app.services.response_service import (
    generate_recommendation_response,
)

from app.services import tmdb_service

from app.services.movie_query_service import (
    get_database_statistics,
    get_movie_details,
    search_movies,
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
    r"^(?:tell me about|details about|details of|information about|info about|know about)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^(?:what is|what's|describe)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
    r"^(?:show me|find)\s+(?:the details of|details about)\s+(?:the movie\s+|movie\s+|film\s+)?(.+?)[?.!]*$",
)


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

    if any(re.search(pattern, message) for pattern in reference_patterns):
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
- Use only the supplied PostgreSQL and TMDB information.
- Do not claim TMDB information came from PostgreSQL.
- You may explain themes and emotional aspects supported by the
  available information.
- Do not invent plot events, cast members, ratings, release dates,
  awards, or other facts.
- If a requested detail is missing, say it is not available in
  the database.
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

    return f"""
You are FeelFlix, a friendly and intelligent movie assistant.

You can help users with movie-related questions, including:
- Movie recommendations
- Movie information
- Genres and languages
- Movie comparisons
- Movie stories and themes
- General movie discussions
- Questions about movies in the database

IMPORTANT RULES:

1. Understand what the user is actually asking.
2. Keep current emotions and desired experiences separate.
3. Respect the user's preferences.
4. Ask for clarification only when genuinely necessary.
5. Never invent movie information or recommendations.
6. Actual recommendations must come from the movie database.
7. Be warm, natural and conversational.
8. Do not claim that a movie will definitely change someone's mood.
9. If database information is unavailable, clearly say so.

CURRENT USER MESSAGE:
{user_message}

EXTRACTED USER INFORMATION:
{extraction}

REMEMBERED CONVERSATION:
{summary}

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
        explanation = (
            "I couldn't find movies matching your request in the "
            "FeelFlix database. Try changing your preferences or "
            "relaxing some filters."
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

@log_chat_duration
def process_chat_message(
    user_message,
    conversation_context=None,
    selected_filters=None,
    limit=10,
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

    # Resolve answers to a previous ambiguous title-versus-mood question.
    pending_question = (
        conversation_context.get("pending_clarification")
        if isinstance(conversation_context, dict)
        else None
    )

    if pending_question:
        title_match = re.search(
            r"movie titled ['\"]([^'\"]+)['\"]",
            pending_question,
            flags=re.IGNORECASE,
        )

        if title_match:
            original_term = title_match.group(1).strip()
            clarification_reply = user_message.lower().strip(" .!?")

            title_replies = {
                "the movie", "movie", "the film", "film",
                "the title", "movie title", "the movie title",
                "i mean the movie", "the movie itself",
            }

            mood_replies = {
                "the mood", "mood", "the feeling", "feeling",
                "the emotion", "emotion", "recommendations",
                "movie recommendations", "recommend movies",
                "movies for that mood",
            }

            if clarification_reply in title_replies:
                user_message = f"Tell me about {original_term}"

            elif clarification_reply in mood_replies:
                user_message = (
                    f"Recommend movies that make me feel {original_term}"
                )

            else:
                # Keep the original ambiguity active if the answer
                # does not clearly select either meaning.
                user_message = original_term

    recommendations = []
    recommendation_result = None
    database_result = None
    movie_result = None
    parsed_query = {}

    movie_title = None
    assistant_response = ""

    # STEP 3: HANDLE DATABASE STATISTICS

    if _is_statistics_request(user_message):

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

        # Resolve conversation references before extracting literal titles.
        movie_title = _resolve_movie_reference(
            user_message,
            conversation_context,
        )

        if not movie_title:
            movie_title = _extract_movie_title(
                user_message
            )

        if movie_title:

            conversation_context = add_user_message(
                conversation_context,
                user_message,
            )

            try:
                logger.info(
                    "Processing database movie information request: %s",
                    movie_title,
                )

                movie_result = _get_movie_details(movie_title)

                single_movie = _get_single_movie_record(movie_result)

                if single_movie:
                    assistant_response = _generate_gemini_movie_explanation(
                        user_message=user_message,
                        requested_title=movie_title,
                        movie=single_movie,
                    )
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

        # STEP 7: HANDLE ORDINARY DATABASE SEARCH

        if _is_movie_search_request(user_message):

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

        elif _needs_clarification(parsed_query):

            assistant_response = _get_clarification_question(
                parsed_query
            )

        # STEP 8: HANDLE MOVIE RECOMMENDATIONS

        elif _should_generate_recommendations(parsed_query):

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

                assistant_response = generate_response(
                    prompt
                )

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
