
"""
FeelFlix - Hybrid Recommendation Service

Pipeline:
    User Query
        -> Parsed Hybrid Query
        -> Movie Retrieval
        -> Hard Constraint Filtering
        -> Emotion-Aware Ranking
        -> Response Preparation
"""

import logging
import time
from difflib import SequenceMatcher

from app.services.retrieval_service import (
    retrieve_movies_for_query,
    normalize_movie_title,
    get_movie_identity,
    normalize_language,
)
from app.services.filter_service import apply_movie_filters
from app.services.ranking_service import rank_movies


logger = logging.getLogger(__name__)


# =====================================================
# CONFIGURATION
# =====================================================

DEFAULT_RECOMMENDATION_LIMIT = 10
DEFAULT_RETRIEVAL_LIMIT = 50

MAX_RECOMMENDATION_LIMIT = 100
MAX_RETRIEVAL_LIMIT = 150


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_query_preferences(parsed_query):
    """Safely return parsed user preferences."""

    return parsed_query if isinstance(parsed_query, dict) else {}


def get_movie_value(movie, field, default=None):
    """Read a movie field from a dictionary or ORM object."""

    if isinstance(movie, dict):
        return movie.get(field, default)

    return getattr(movie, field, default)


def get_movie_details(movie):
    """Convert a Movie object into a response-friendly dictionary."""

    fields = (
        "id",
        "title",
        "original_title",
        "release_year",
        "language",
        "original_language",
        "overview",
        "storyline",
        "tagline",
        "genres",
        "keywords",
        "runtime",
        "content_rating",
        "rating",
        "vote_count",
        "popularity",
        "poster_path",
        "emotional_experiences",
        "primary_emotions",
        "secondary_emotions",
        "mood_tags",
        "emotional_intensity",
        "emotional_tone",
        "ending_type",
        "is_happy_ending",
        "themes",
        "streaming_providers",
        "streaming_region",
    )

    return {
        field: get_movie_value(movie, field)
        for field in fields
    }


def get_applied_preferences(parsed_query):
    """Return active preferences for response transparency."""

    preferences = get_query_preferences(parsed_query)

    preference_keys = (
        "current_emotion",
        "current_emotions",
        "current_mood",
        "desired_emotions",
        "desired_experiences",
        "desired_experience",
        "target_emotion",
        "emotion_direction",
        "recommendation_strategy",
        "genres",
        "language",
        "original_language",
        "story_preferences",
        "ending_preference",
        "release_year",
        "min_year",
        "max_year",
        "min_rating",
        "max_rating",
        "min_runtime",
        "max_runtime",
        "duration_preference",
        "content_rating",
        "themes",
        "keywords",
        "streaming_providers",
        "is_happy_ending",
        "avoid",
    )

    return {
        key: preferences[key]
        for key in preference_keys
        if preferences.get(key) is not None
    }


def validate_recommendation_limits(limit, retrieval_limit):
    """Validate recommendation and retrieval limits."""

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_RECOMMENDATION_LIMIT
    ):
        raise ValueError(
            "limit must be an integer between 1 and 100."
        )

    if (
        isinstance(retrieval_limit, bool)
        or not isinstance(retrieval_limit, int)
        or not limit <= retrieval_limit <= MAX_RETRIEVAL_LIMIT
    ):
        raise ValueError(
            "retrieval_limit must be an integer "
            "between limit and 150."
        )


def _normalized_duplicate_title(title):
    """Normalize a title, removing only the known SFM suffix."""

    normalized = normalize_movie_title(title)

    if normalized.endswith(" sfm"):
        normalized = normalized[:-4].strip()

    return normalized


def _normalized_movie_language(movie):
    """Return a normalized language code, or None if unknown."""

    language = (
        get_movie_value(movie, "language")
        or get_movie_value(movie, "original_language")
    )

    if not language:
        return None

    normalized = normalize_language(str(language))

    return normalized[0] if normalized else str(language).strip().casefold()


def _same_missing_year_movie(first, second):
    """
    Conservatively identify duplicates when one release year is missing.

    Requires matching title/language, strongly similar plot descriptions,
    and compatible known runtimes.
    """

    first_title = _normalized_duplicate_title(
        get_movie_value(first, "title")
    )
    second_title = _normalized_duplicate_title(
        get_movie_value(second, "title")
    )

    if not first_title or first_title != second_title:
        return False

    first_year = get_movie_value(first, "release_year")
    second_year = get_movie_value(second, "release_year")

    # This fallback is only for a missing year, never conflicting years.
    if first_year is not None and second_year is not None:
        return False

    first_language = _normalized_movie_language(first)
    second_language = _normalized_movie_language(second)

    if not first_language or first_language != second_language:
        return False

    first_runtime = get_movie_value(first, "runtime")
    second_runtime = get_movie_value(second, "runtime")

    if first_runtime is None or second_runtime is None:
        return False

    try:
        if abs(float(first_runtime) - float(second_runtime)) > 5:
            return False
    except (TypeError, ValueError):
        return False

    first_overview = " ".join(
        str(get_movie_value(first, "overview") or "").casefold().split()
    )
    second_overview = " ".join(
        str(get_movie_value(second, "overview") or "").casefold().split()
    )

    if len(first_overview) < 60 or len(second_overview) < 60:
        return False

    similarity = SequenceMatcher(
        None,
        first_overview,
        second_overview,
    ).ratio()

    return similarity >= 0.92


def prepare_ranked_recommendations(ranked_movies, limit=None):
    """Convert ranked records and remove duplicates in ranking order."""

    recommendations = []
    accepted_movies = []
    seen_ids = set()
    seen_identities = set()
    duplicate_count = 0

    if limit is not None and (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    if not isinstance(ranked_movies, list):
        logger.warning(
            "Ranking service returned an invalid result."
        )
        return recommendations

    for item in ranked_movies:

        if not isinstance(item, dict):
            continue

        movie = item.get("movie")

        if movie is None:
            continue

        movie_details = get_movie_details(movie)

        if not movie_details.get("title"):
            logger.warning(
                "Skipping a ranked movie without a title."
            )
            continue

        movie_id = movie_details.get("id")
        identity = get_movie_identity(movie)

        if movie_id is not None and movie_id in seen_ids:
            duplicate_count += 1
            continue

        if identity is not None and identity in seen_identities:
            duplicate_count += 1
            continue

        if any(
            _same_missing_year_movie(movie, accepted)
            for accepted in accepted_movies
        ):
            duplicate_count += 1
            continue

        movie_details["recommendation_score"] = item.get(
            "score"
        )

        movie_details["score_breakdown"] = (
            item.get("component_scores")
            if isinstance(item.get("component_scores"), dict)
            else {}
        )

        recommendations.append(movie_details)
        accepted_movies.append(movie)

        if movie_id is not None:
            seen_ids.add(movie_id)

        if identity is not None:
            seen_identities.add(identity)

        if limit is not None and len(recommendations) >= limit:
            break

    if duplicate_count:
        logger.info(
            "Removed %s duplicate ranked movie records.",
            duplicate_count,
        )

    return recommendations


def build_recommendation_response(
    message,
    recommendations,
    total_retrieved,
    total_filtered,
    applied_preferences,
    strategy,
):
    """Build a consistent recommendation response."""

    return {
        "success": True,
        "message": message,
        "total_retrieved": total_retrieved,
        "total_filtered": total_filtered,
        "total_recommended": len(recommendations),
        "filters_applied": applied_preferences,
        "recommendation_strategy": strategy,
        "recommendations": recommendations,
    }


# =====================================================
# RECOMMENDATION PIPELINE
# =====================================================

def get_recommendations(
    user_query,
    parsed_query=None,
    limit=DEFAULT_RECOMMENDATION_LIMIT,
    retrieval_limit=DEFAULT_RETRIEVAL_LIMIT,
    exclude_movie_ids=None,
    exclude_movie_titles=None,
):
    """
    Generate hybrid emotion-aware movie recommendations.

    Explicit user constraints are enforced by the filter service.
    Emotional relevance is handled by the ranking service.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    validate_recommendation_limits(
        limit=limit,
        retrieval_limit=retrieval_limit,
    )

    preferences = get_query_preferences(parsed_query)

    applied_preferences = get_applied_preferences(
        preferences
    )

    strategy = preferences.get(
        "recommendation_strategy",
        "general_recommendation",
    )

    query = user_query.strip()

    logger.info(
        "Starting FeelFlix recommendation pipeline."
    )

    logger.info(
        "Active preferences: %s",
        list(applied_preferences.keys()),
    )

    # ----------------------------------------------
    # STEP 1: RETRIEVE MOVIES
    # ----------------------------------------------

    retrieved_movies = retrieve_movies_for_query(
        user_query=query,
        parsed_query=preferences,
        limit=retrieval_limit,
        exclude_movie_ids=exclude_movie_ids,
        exclude_movie_titles=exclude_movie_titles,
    )

    if not isinstance(retrieved_movies, list):
        logger.error(
            "Retrieval service returned an invalid result."
        )
        retrieved_movies = []

    total_retrieved = len(retrieved_movies)

    logger.info(
        "Retrieved %s candidate movies.",
        total_retrieved,
    )

    # Exclude movies already shown in the current conversation search.
    excluded_ids = {
        str(value)
        for value in (exclude_movie_ids or [])
        if value is not None
    }

    excluded_titles = {
        normalize_movie_title(str(value))
        for value in (exclude_movie_titles or [])
        if value
    }

    if excluded_ids or excluded_titles:
        remaining_movies = []

        for movie in retrieved_movies:
            movie_id = get_movie_value(movie, "id")
            movie_title = get_movie_value(movie, "title")

            if movie_id is not None and str(movie_id) in excluded_ids:
                continue

            if (
                movie_title
                and normalize_movie_title(str(movie_title)) in excluded_titles
            ):
                continue

            remaining_movies.append(movie)

        excluded_count = len(retrieved_movies) - len(remaining_movies)

        logger.info(
            "Excluded %s previously shown movies.",
            excluded_count,
        )

        retrieved_movies = remaining_movies

    if not retrieved_movies:
        return build_recommendation_response(
            message=(
                "There are no new matching movies left in the retrieved "
                "results. Try a different search or broaden your preferences."
            ),
            recommendations=[],
            total_retrieved=total_retrieved,
            total_filtered=0,
            applied_preferences=applied_preferences,
            strategy=strategy,
        )

    # ----------------------------------------------
    # STEP 2: HARD CONSTRAINT FILTERING
    # ----------------------------------------------

    filter_start = time.perf_counter()
    filtered_movies = apply_movie_filters(
        movies=retrieved_movies,
        parsed_query=preferences,
    )

    if not isinstance(filtered_movies, list):
        logger.error(
            "Filter service returned an invalid result."
        )
        filtered_movies = []

    filter_ms = (time.perf_counter() - filter_start) * 1000
    logger.info("PERF movie_filter_ms=%.2f", filter_ms)
    total_filtered = len(filtered_movies)

    logger.info(
        "Movies remaining after filtering: %s",
        total_filtered,
    )

    if not filtered_movies:
        return build_recommendation_response(
            message=(
                "No movies matched all your preferences. "
                "Try relaxing some filters."
            ),
            recommendations=[],
            total_retrieved=total_retrieved,
            total_filtered=0,
            applied_preferences=applied_preferences,
            strategy=strategy,
        )

    # ----------------------------------------------
    # STEP 3: EMOTION-AWARE RANKING
    # ----------------------------------------------

    ranking_start = time.perf_counter()
    ranked_movies = rank_movies(
        movies=filtered_movies,
        parsed_query=preferences,
        top_k=limit,
    )

    ranking_ms = (time.perf_counter() - ranking_start) * 1000
    logger.info("PERF movie_ranking_ms=%.2f", ranking_ms)

    # ----------------------------------------------
    # STEP 4: PREPARE MOVIE RECORDS
    # ----------------------------------------------

    preparation_start = time.perf_counter()
    recommendations = prepare_ranked_recommendations(
        ranked_movies,
        limit=limit,
    )

    preparation_ms = (time.perf_counter() - preparation_start) * 1000
    logger.info("PERF recommendation_preparation_ms=%.2f", preparation_ms)

    logger.info(
        "Recommendation pipeline completed. "
        "Retrieved=%s Filtered=%s Recommended=%s",
        total_retrieved,
        total_filtered,
        len(recommendations),
    )

    # ----------------------------------------------
    # STEP 5: RETURN RESPONSE
    # ----------------------------------------------

    message = (
        "Movie recommendations generated successfully."
        if recommendations
        else "No recommendations could be generated."
    )

    return build_recommendation_response(
        message=message,
        recommendations=recommendations,
        total_retrieved=total_retrieved,
        total_filtered=total_filtered,
        applied_preferences=applied_preferences,
        strategy=strategy,
    )


# =====================================================
# SIMPLE RECOMMENDATION HELPER
# =====================================================

def recommend_movies(
    user_query,
    parsed_query=None,
    limit=DEFAULT_RECOMMENDATION_LIMIT,
):
    """Return only the recommended movie list."""

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_RECOMMENDATION_LIMIT
    ):
        raise ValueError(
            "limit must be an integer between 1 and 100."
        )

    retrieval_limit = min(
        MAX_RETRIEVAL_LIMIT,
        max(DEFAULT_RETRIEVAL_LIMIT, limit * 5),
    )

    result = get_recommendations(
        user_query=user_query,
        parsed_query=parsed_query,
        limit=limit,
        retrieval_limit=retrieval_limit,
    )

    return result["recommendations"]


# =====================================================
# MAIN TEST
# =====================================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    query = (
        "I feel sad and anxious and want "
        "a comforting movie."
    )

    sample_preferences = {
        "current_emotions": ["sadness", "anxiety"],
        "current_mood": "sadness",
        "desired_emotions": ["happiness", "peace"],
        "desired_experiences": ["comforting", "healing"],
        "target_emotion": "happiness",
        "emotion_direction": "CHANGE",
        "recommendation_strategy": "change_current_mood",
    }

    try:
        result = get_recommendations(
            user_query=query,
            parsed_query=sample_preferences,
            limit=5,
            retrieval_limit=50,
        )

        print("\n========== FEELFLIX RECOMMENDATIONS ==========")
        print("Status:", result["success"])
        print("Message:", result["message"])
        print("Retrieved:", result["total_retrieved"])
        print("Filtered:", result["total_filtered"])
        print("Recommended:", result["total_recommended"])
        print("Filters:", result["filters_applied"])

        for index, movie in enumerate(
            result["recommendations"],
            start=1,
        ):
            print(
                f"\n{index}. {movie['title']} "
                f"({movie['release_year']})"
            )

            print("Score:", movie["recommendation_score"])
            print("Rating:", movie["rating"])
            print("Votes:", movie["vote_count"])
            print("Genres:", movie["genres"])
            print(
                "Experience:",
                movie["emotional_experiences"],
            )
            print("Ending:", movie["ending_type"])

        print("\n==============================================")

    except Exception:
        logger.exception(
            "Recommendation pipeline test failed."
        )
