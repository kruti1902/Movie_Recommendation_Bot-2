
"""
FeelFlix - Recommendation Service

Connects movie retrieval, filtering, and ranking
to generate emotion-aware recommendations.
"""

import logging

from app.services.retrieval_service import retrieve_movies_for_query
from app.services.filter_service import apply_movie_filters
from app.services.ranking_service import rank_movies


logger = logging.getLogger(__name__)

DEFAULT_RECOMMENDATION_LIMIT = 10
MAX_RECOMMENDATION_LIMIT = 100


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_query_preferences(parsed_query):
    """Safely return parsed user preferences."""

    if isinstance(parsed_query, dict):
        return parsed_query

    return {}


def get_movie_details(movie):
    """Convert a Movie object into a response-friendly dictionary."""

    return {
        "id": getattr(movie, "id", None),
        "title": getattr(movie, "title", None),
        "original_title": getattr(movie, "original_title", None),
        "release_year": getattr(movie, "release_year", None),
        "language": getattr(movie, "language", None),
        "original_language": getattr(movie, "original_language", None),
        "overview": getattr(movie, "overview", None),
        "storyline": getattr(movie, "storyline", None),
        "tagline": getattr(movie, "tagline", None),
        "genres": getattr(movie, "genres", None),
        "keywords": getattr(movie, "keywords", None),
        "runtime": getattr(movie, "runtime", None),
        "content_rating": getattr(movie, "content_rating", None),
        "rating": getattr(movie, "rating", None),
        "vote_count": getattr(movie, "vote_count", None),
        "popularity": getattr(movie, "popularity", None),
        "poster_path": getattr(movie, "poster_path", None),
        "emotional_experiences": getattr(
            movie, "emotional_experiences", None
        ),
        "primary_emotions": getattr(
            movie, "primary_emotions", None
        ),
        "secondary_emotions": getattr(
            movie, "secondary_emotions", None
        ),
        "mood_tags": getattr(movie, "mood_tags", None),
        "emotional_intensity": getattr(
            movie, "emotional_intensity", None
        ),
        "emotional_tone": getattr(
            movie, "emotional_tone", None
        ),
        "ending_type": getattr(movie, "ending_type", None),
        "is_happy_ending": getattr(
            movie, "is_happy_ending", None
        ),
        "themes": getattr(movie, "themes", None),
        "streaming_providers": getattr(
            movie, "streaming_providers", None
        ),
        "streaming_region": getattr(movie, "streaming_region", None),
    }


def get_applied_preferences(parsed_query):
    """
    Return only active user preferences for response transparency.

    This does not change filtering or ranking. It helps the UI explain
    which constraints were passed into the recommendation pipeline.
    """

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


# --------------------------------------------------
# RECOMMENDATION PIPELINE
# --------------------------------------------------

def get_recommendations(
    user_query,
    parsed_query=None,
    limit=DEFAULT_RECOMMENDATION_LIMIT,
    retrieval_limit=50,
):
    """
    Generate emotion-aware movie recommendations.

    Flow:
        User query
            -> Retrieve movies
            -> Filter movies
            -> Rank movies
            -> Prepare response
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    if not isinstance(limit, int) or not 1 <= limit <= MAX_RECOMMENDATION_LIMIT:
        raise ValueError(
            "limit must be an integer between 1 and 100."
        )

    if (
        not isinstance(retrieval_limit, int)
        or not limit <= retrieval_limit <= MAX_RECOMMENDATION_LIMIT
    ):
        raise ValueError(
            "retrieval_limit must be an integer "
            "between limit and 100."
        )

    preferences = get_query_preferences(parsed_query)
    applied_preferences = get_applied_preferences(preferences)

    logger.info("Starting FeelFlix recommendation pipeline.")
    logger.info(
        "Active recommendation preferences: %s",
        list(applied_preferences.keys()),
    )

    # ----------------------------------------------
    # STEP 1: RETRIEVE MOVIES
    # ----------------------------------------------

    retrieved_movies = retrieve_movies_for_query(
        user_query=user_query.strip(),
        parsed_query=preferences,
        limit=retrieval_limit,
    )

    total_retrieved = len(retrieved_movies)

    logger.info(
        "Retrieved %s candidate movies.",
        total_retrieved
    )

    if not retrieved_movies:
        return {
            "success": True,
            "message": "No matching movies were found.",
            "total_retrieved": 0,
            "total_filtered": 0,
            "filters_applied": applied_preferences,
            "recommendations": [],
        }

    # ----------------------------------------------
    # STEP 2: FILTER MOVIES
    # ----------------------------------------------

    filtered_movies = apply_movie_filters(
        movies=retrieved_movies,
        parsed_query=preferences,
    )

    total_filtered = len(filtered_movies)

    logger.info(
        "Movies remaining after filtering: %s",
        total_filtered
    )

    # Do not bypass user filters when no candidates remain.
    if not filtered_movies:
        logger.info(
            "No movies matched the requested filters."
        )

        return {
            "success": True,
            "message": (
                "No movies matched all your preferences. "
                "Try relaxing some filters."
            ),
            "total_retrieved": total_retrieved,
            "total_filtered": 0,
            "filters_applied": applied_preferences,
            "recommendations": [],
        }

    # ----------------------------------------------
    # STEP 3: RANK MOVIES
    # ----------------------------------------------

    ranked_movies = rank_movies(
        movies=filtered_movies,
        parsed_query=preferences,
        top_k=limit,
    )

    # ----------------------------------------------
    # STEP 4: PREPARE RESPONSE
    # ----------------------------------------------

    recommendations = []

    for item in ranked_movies:

        movie = item["movie"]

        movie_details = get_movie_details(movie)

        movie_details["recommendation_score"] = item["score"]

        movie_details["score_breakdown"] = (
            item["component_scores"]
        )

        recommendations.append(movie_details)

    logger.info(
        "Recommendation pipeline completed. "
        "Returning %s movies.",
        len(recommendations)
    )

    # ----------------------------------------------
    # STEP 5: RETURN RESPONSE
    # ----------------------------------------------

    return {
        "success": True,
        "message": (
            "Movie recommendations generated successfully."
            if recommendations
            else "No recommendations could be generated."
        ),
        "total_retrieved": total_retrieved,
        "total_filtered": total_filtered,
        "filters_applied": applied_preferences,
        "recommendations": recommendations,
    }


# --------------------------------------------------
# SIMPLE RECOMMENDATION HELPER
# --------------------------------------------------

def recommend_movies(user_query, parsed_query=None, limit=10):
    """Simple function for other application modules."""

    result = get_recommendations(
        user_query=user_query,
        parsed_query=parsed_query,
        limit=limit,
    )

    return result["recommendations"]


# --------------------------------------------------
# MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    query = "I feel sad and anxious and want a comforting movie."

    sample_preferences = {
        "current_emotions": ["sadness", "anxiety"],
        "current_mood": "sadness",
        "desired_emotions": ["happiness", "peace"],
        "desired_experiences": ["comforting", "healing"],
        "target_emotion": "happiness",
        "emotion_direction": "CHANGE",
    }

    try:
        result = get_recommendations(
            user_query=query,
            parsed_query=sample_preferences,
            limit=5,
        )

        print("\n========== FEELFLIX RECOMMENDATIONS ==========")

        print("Status:", result["success"])
        print("Message:", result["message"])
        print("Retrieved:", result["total_retrieved"])
        print("Filtered:", result["total_filtered"])
        print("Filters:", result.get("filters_applied", {}))

        for index, movie in enumerate(
            result["recommendations"], start=1
        ):
            print(
                f"\n{index}. {movie['title']} "
                f"({movie['release_year']})"
            )

            print("Score:", movie["recommendation_score"])
            print("Genres:", movie["genres"])
            print(
                "Experience:",
                movie["emotional_experiences"]
            )
            print("Ending:", movie["ending_type"])

        print(
            "\nTotal recommendations:",
            len(result["recommendations"])
        )

        print("==============================================")

    except Exception:
        logger.exception(
            "Recommendation pipeline test failed."
        )
