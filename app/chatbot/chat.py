
"""
FeelFlix - Main Chatbot Controller

Connects:
1. Query parser
2. Emotion engine
3. Conversation context
4. Movie recommendation pipeline
5. Database question handling
6. Movie information and search
7. Gemini response generation
"""

import logging
import re

from app.chatbot.query_parser import parse_user_query, detect_language

from app.chatbot.conversation_context import (
    create_conversation_context,
    update_conversation_context,
    add_assistant_message,
    get_conversation_summary,
)

from app.llm import generate_response

from app.db import SessionLocal

from app.services.recommendation_service import (
    get_recommendations,
)

from app.services.response_service import (
    generate_recommendation_response,
)

from app.services.movie_query_service import (
    get_database_statistics,
    get_movie_details,
    search_movies,
)


logger = logging.getLogger(__name__)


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
            search_text = match.group(1).strip(" \"'?.!")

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

        if isinstance(value, list):
            value = ", ".join(
                str(item) for item in value
            )

        if isinstance(value, bool):
            value = "Yes" if value else "No"

        lines.append(
            f"- **{label}:** {value}"
        )

    return "\n".join(lines)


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

def _merge_selected_filters(parsed_query, selected_filters, user_message):
    """Combine sidebar filters with the latest explicit chat preferences.

    Precedence:
    1. Sidebar selections provide defaults.
    2. Explicit preferences in the current message override matching sidebar fields.
    3. Older conversation preferences do not override the current sidebar selection.
    """

    if not isinstance(parsed_query, dict):
        parsed_query = {}
    else:
        parsed_query = dict(parsed_query)

    if not isinstance(selected_filters, dict):
        selected_filters = {}

    supported_fields = {
        "language", "genres", "release_year", "min_year", "max_year",
        "min_runtime", "max_runtime", "min_rating", "max_rating",
        "ending_preference", "desired_emotions",
        "desired_experiences", "avoid",
        "content_rating", "themes", "keywords", "streaming_providers",
        "is_happy_ending",
    }

    def has_filter_value(value):
        if value is None or value == "":
            return False
        if isinstance(value, (list, tuple, set, dict)) and not value:
            return False
        return True

    # Sidebar selections are the defaults.
    for field in supported_fields:
        value = selected_filters.get(field)
        if not has_filter_value(value):
            continue
        if field == "ending_preference" and str(value).lower() == "any":
            continue
        parsed_query[field] = value

    # Override only with fields explicitly extracted from the latest message.
    # raw_extraction includes conversation history and must not be used here.
    latest = parsed_query.get("latest_extraction", {})
    if not isinstance(latest, dict):
        latest = {}

    for field in (
        "language", "genres", "release_year", "min_year", "max_year",
        "min_runtime", "max_runtime", "min_rating", "max_rating",
        "ending_preference", "desired_emotions",
        "desired_experiences", "avoid",
        "content_rating", "themes", "keywords", "streaming_providers",
        "is_happy_ending",
    ):
        value = latest.get(field)
        if not has_filter_value(value):
            continue
        if field == "ending_preference" and str(value).lower() == "any":
            continue
        parsed_query[field] = value

    # Explicit language in the current message takes precedence as well.
    message_language = detect_language(user_message)
    if message_language:
        parsed_query["language"] = message_language

    # Keep a copy of sidebar selections for response/debug visibility.
    # The recommendation service still receives the merged query above.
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

    # Support multiple current emotions.
    current_emotions = conversation_context.get(
        "current_emotions",
        [],
    )

    # Backward compatibility with the older context structure.
    if not current_emotions:
        current_mood = conversation_context.get(
            "current_mood"
        )

        if current_mood:
            current_emotions = [current_mood]

    # Support the new plural experience field.
    desired = conversation_context.get(
        "desired_experiences",
        [],
    )

    # Backward compatibility with the older singular field.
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
):
    """Retrieve, filter, rank and explain recommendations."""

    recommendation_result = get_recommendations(
        user_query=user_message,
        parsed_query=parsed_query,
        limit=5,
        retrieval_limit=50,
    )

    recommendations = recommendation_result.get(
        "recommendations",
        [],
    )

    explanation = generate_recommendation_response(
        user_query=user_message,
        parsed_query=parsed_query,
        recommendations=recommendations,
    )

    return {
        "recommendation_result": recommendation_result,
        "recommendations": recommendations,
        "response": explanation,
    }


# --------------------------------------------------
# MAIN CHATBOT CONTROLLER
# --------------------------------------------------

def process_chat_message(
    user_message,
    conversation_context=None,
    selected_filters=None,
):
    """
    Main function called whenever a user sends a message.

    Routes messages to:
    - Database statistics
    - Movie details
    - General movie search
    - Movie recommendations
    - General conversation
    """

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

    recommendations = []
    recommendation_result = None
    database_result = None
    movie_result = None
    parsed_query = {}

    movie_title = None
    search_text = None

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

        movie_title = _extract_movie_title(
            user_message
        )

        if movie_title:

            try:
                logger.info(
                    "Processing movie details request: %s",
                    movie_title,
                )

                movie_result = _get_movie_details(
                    movie_title
                )

                assistant_response = _format_movie_details_response(
                    movie_result,
                    movie_title,
                )

            except Exception:
                logger.exception(
                    "Movie details lookup failed."
                )

                assistant_response = (
                    "I'm unable to retrieve that movie's information "
                    "right now. Please try again."
                )

        # STEP 5: HANDLE GENERAL MOVIE SEARCH

        elif _is_movie_search_request(user_message):

            search_text = _extract_search_text(
                user_message
            )

            if search_text:

                try:
                    logger.info(
                        "Processing movie database search: %s",
                        search_text,
                    )

                    movie_result = _search_movie_database(
                        search_text
                    )

                    assistant_response = _format_movie_search_results(
                        movie_result,
                        search_text,
                    )

                except Exception:
                    logger.exception(
                        "Movie database search failed."
                    )

                    assistant_response = (
                        "I'm unable to search the movie database "
                        "right now. Please try again."
                    )

            else:

                assistant_response = (
                    "What kind of movie would you like me to search for?"
                )

    # STEP 6: PARSE OTHER USER MESSAGES
    # Database statistics, movie details and movie searches
    # do not need to pass through the emotion parser.

    should_parse_query = (
        not _is_statistics_request(user_message)
        and not movie_title
        and not _is_movie_search_request(user_message)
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

        # STEP 6A: COMBINE OPTIONAL SIDEBAR FILTERS WITH CHAT QUERY
        parsed_query = _merge_selected_filters(
            parsed_query=parsed_query,
            selected_filters=selected_filters or {},
            user_message=user_message,
        )

        # STEP 7: UPDATE CONVERSATION CONTEXT

        conversation_context = update_conversation_context(
            context=conversation_context,
            parsed_query=parsed_query,
            user_message=user_message,
        )

        # STEP 8: HANDLE CLARIFICATION

        if _needs_clarification(parsed_query):

            assistant_response = _get_clarification_question(
                parsed_query
            )

        # STEP 9: HANDLE MOVIE RECOMMENDATIONS

        elif _should_generate_recommendations(parsed_query):

            try:
                logger.info(
                    "Processing movie recommendation request."
                )

                result = _process_recommendation_request(
                    user_message=user_message,
                    parsed_query=parsed_query,
                )

                recommendation_result = result[
                    "recommendation_result"
                ]

                recommendations = result[
                    "recommendations"
                ]

                assistant_response = result[
                    "response"
                ]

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

        # STEP 10: HANDLE GENERAL CONVERSATION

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

    # STEP 11: SAVE ASSISTANT RESPONSE

    conversation_context = add_assistant_message(
        conversation_context,
        assistant_response,
    )

    # STEP 12: RETURN RESPONSE TO FRONTEND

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
