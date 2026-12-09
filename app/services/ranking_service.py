
"""
FeelFlix - Ranking Service

Ranks movies using emotional relevance, emotional intensity,
semantic similarity, genres, ending preferences, ratings,
and popularity.

Desired emotional experiences receive priority over the
user's current emotional state.
"""

import logging
from math import isfinite, log1p


logger = logging.getLogger(__name__)


# =====================================================
# 1. CONFIGURATION
# =====================================================

DEFAULT_TOP_K = 10

WEIGHTS = {
    "experience": 0.30,
    "emotion": 0.25,
    "similarity": 0.18,
    "genre": 0.10,
    "ending": 0.05,
    "intensity": 0.05,
    "rating": 0.06,
    "popularity": 0.01,
}


# =====================================================
# 2. HELPERS
# =====================================================

def normalize_list(value):
    """Convert strings and collections into normalized lists."""

    if value is None:
        return []

    if isinstance(value, str):
        value = value.replace("|", ",").replace(";", ",")

        return list(dict.fromkeys(
            item.strip().lower().replace("-", "_").replace(" ", "_")
            for item in value.split(",")
            if item.strip()
        ))

    if isinstance(value, (list, tuple, set)):
        normalized = []

        for item in value:
            if item is not None:
                normalized.extend(normalize_list(str(item)))

        return list(dict.fromkeys(normalized))

    return []


def safe_number(value, default=0.0):
    """Convert a value into a safe finite number."""

    try:
        number = float(value)

        if not isfinite(number):
            return default

        return number

    except (TypeError, ValueError):
        return default


def get_movie_list(movie, field):
    """Safely retrieve and normalize a movie list field."""

    return normalize_list(getattr(movie, field, None))


def get_first_movie_value(movie, *fields):
    """Return the first available non-None movie attribute."""

    for field in fields:
        value = getattr(movie, field, None)

        if value is not None:
            return value

    return None


def get_preferences(parsed_query):
    """Extract user preferences safely."""

    if not isinstance(parsed_query, dict):
        return {}

    return parsed_query


# =====================================================
# 3. EMOTIONAL EXPERIENCE SCORE
# =====================================================

def calculate_experience_score(movie, preferences):
    """
    Score how closely movie experiences match the user's
    desired emotional experiences.
    """

    desired = normalize_list(
        preferences.get("desired_experiences")
    )

    # Backward compatibility.
    if not desired:
        desired = normalize_list(
            preferences.get("desired_experience")
        )

    if not desired:
        return 0.5

    actual = get_movie_list(
        movie,
        "emotional_experiences"
    )

    # Unknown metadata is neutral, not a confirmed match.
    if not actual:
        return 0.5

    matches = len(set(desired) & set(actual))

    return min(
        matches / len(set(desired)),
        1.0
    )


# =====================================================
# 4. EMOTION SCORE
# =====================================================

def calculate_emotion_score(movie, preferences):
    """
    Score emotional relevance.

    Desired emotions are more important than current emotions.
    """

    desired_emotions = normalize_list(
        preferences.get("desired_emotions")
    )

    desired_emotions.extend(
        normalize_list(
            preferences.get("target_emotion")
        )
    )

    desired_emotions = list(
        dict.fromkeys(desired_emotions)
    )

    current_emotions = normalize_list(
        preferences.get("current_emotions")
    )

    # Backward compatibility.
    if not current_emotions:
        current_emotions = normalize_list(
            preferences.get("current_emotion")
        )

    if not desired_emotions and not current_emotions:
        return 0.5

    actual_emotions = (
        get_movie_list(movie, "primary_emotions")
        + get_movie_list(movie, "secondary_emotions")
    )

    actual_emotions = list(dict.fromkeys(actual_emotions))

    if not actual_emotions:
        return 0.5

    desired_score = 0.5
    current_score = 0.5

    if desired_emotions:
        desired_matches = len(
            set(desired_emotions) & set(actual_emotions)
        )

        desired_score = min(
            desired_matches / len(set(desired_emotions)),
            1.0
        )

    if current_emotions:
        current_matches = len(
            set(current_emotions) & set(actual_emotions)
        )

        current_score = min(
            current_matches / len(set(current_emotions)),
            1.0
        )

    # Desired emotional destination receives 75% importance.
    if desired_emotions and current_emotions:
        return (
            desired_score * 0.75
            + current_score * 0.25
        )

    if desired_emotions:
        return desired_score

    return current_score


# =====================================================
# 5. SIMILARITY SCORE
# =====================================================

def calculate_similarity_score(movie):
    """Convert cosine distance into a normalized score."""

    distance = getattr(
        movie,
        "similarity_distance",
        None
    )

    if distance is None:
        return 0.5

    distance = safe_number(
        distance,
        default=1.0
    )

    return max(
        0.0,
        min(1.0, 1.0 - distance)
    )


# =====================================================
# 6. GENRE SCORE
# =====================================================

def calculate_genre_score(movie, preferences):
    """Calculate genre preference matching."""

    desired = normalize_list(
        preferences.get("genres")
    )

    if not desired:
        return 0.5

    actual = get_movie_list(
        movie,
        "genres"
    )

    if not actual:
        return 0.5

    matches = len(
        set(desired) & set(actual)
    )

    return min(
        matches / len(set(desired)),
        1.0
    )


# =====================================================
# 7. INTENSITY SCORE
# =====================================================

def calculate_intensity_score(movie, preferences):
    """
    Compare requested intensity with movie intensity.

    Supports either 'intensity' or 'emotional_intensity'
    as the movie metadata field.
    """

    requested = preferences.get("intensity")

    if requested is None:
        return 0.5

    try:
        requested = int(requested)
    except (TypeError, ValueError):
        return 0.5

    if not 1 <= requested <= 5:
        return 0.5

    actual = get_first_movie_value(
        movie,
        "intensity",
        "emotional_intensity"
    )

    if actual is None:
        return 0.5

    actual = safe_number(actual, default=-1)

    if not 1 <= actual <= 5:
        return 0.5

    # A difference of one level receives a good score.
    # Larger differences reduce the score progressively.
    return max(
        0.0,
        1.0 - (abs(requested - actual) / 4.0)
    )


# =====================================================
# 8. RATING SCORE
# =====================================================

def calculate_rating_score(movie):
    """Normalize movie rating from 0 to 10."""

    rating = safe_number(
        getattr(movie, "rating", None)
    )

    return max(
        0.0,
        min(rating / 10.0, 1.0)
    )


# =====================================================
# 9. POPULARITY SCORE
# =====================================================

def calculate_popularity_score(movie):
    """Apply logarithmic normalization to popularity."""

    popularity = safe_number(
        getattr(movie, "popularity", None)
    )

    if popularity <= 0:
        return 0.0

    return min(
        1.0,
        log1p(popularity) / 10.0
    )


# =====================================================
# 10. ENDING SCORE
# =====================================================


def calculate_ending_score(movie, preferences):
    """Check whether the ending matches user preference."""

    desired = preferences.get("ending_preference")

    if not desired or str(desired).lower() == "any":
        return 0.5

    desired = str(desired).strip().lower()
    actual = getattr(movie, "ending_type", None)

    if actual and str(actual).lower() != "unknown":
        actual = str(actual).strip().lower()
        return 1.0 if actual == desired else 0.0

    is_happy_ending = getattr(movie, "is_happy_ending", None)

    if is_happy_ending is not None:
        if desired in ("happy", "positive", "uplifting"):
            return 1.0 if is_happy_ending else 0.0

        if desired in ("sad", "tragic", "unhappy"):
            return 0.0 if is_happy_ending else 1.0

    return 0.5


def calculate_movie_score(movie, parsed_query=None):
    """Calculate the final weighted recommendation score."""

    preferences = get_preferences(parsed_query)

    scores = {
        "experience": calculate_experience_score(
            movie, preferences
        ),
        "emotion": calculate_emotion_score(
            movie, preferences
        ),
        "similarity": calculate_similarity_score(movie),
        "genre": calculate_genre_score(
            movie, preferences
        ),
        "ending": calculate_ending_score(
            movie, preferences
        ),
        "intensity": calculate_intensity_score(
            movie, preferences
        ),
        "rating": calculate_rating_score(movie),
        "popularity": calculate_popularity_score(movie),
    }

    active_weights = dict(WEIGHTS)

    # Activate emotional experience scoring only when requested.
    if not (
        normalize_list(
            preferences.get("desired_experiences")
        )
        or normalize_list(
            preferences.get("desired_experience")
        )
    ):
        active_weights.pop("experience")

    # Activate emotion scoring only when emotion information exists.
    if not (
        normalize_list(
            preferences.get("desired_emotions")
        )
        or normalize_list(
            preferences.get("target_emotion")
        )
        or normalize_list(
            preferences.get("current_emotions")
        )
        or normalize_list(
            preferences.get("current_emotion")
        )
    ):
        active_weights.pop("emotion")

    # Activate genre scoring only when genres are requested.
    if not normalize_list(
        preferences.get("genres")
    ):
        active_weights.pop("genre")

    # Activate ending scoring only when an ending is requested.
    ending_preference = preferences.get(
        "ending_preference",
        "any"
    )

    if (
        not ending_preference
        or str(ending_preference).lower() == "any"
    ):
        active_weights.pop("ending")

    # Activate intensity scoring only when intensity is requested.
    if preferences.get("intensity") is None:
        active_weights.pop("intensity")

    total_weight = sum(active_weights.values())

    if total_weight == 0:
        final_score = 0.0

    else:
        final_score = sum(
            scores[key] * weight
            for key, weight in active_weights.items()
        ) / total_weight

    return {
        "final_score": round(final_score, 4),
        "component_scores": {
            key: round(value, 4)
            for key, value in scores.items()
        },
    }


# =====================================================
# 12. RANK MOVIES
# =====================================================

def rank_movies(
    movies,
    parsed_query=None,
    top_k=DEFAULT_TOP_K
):
    """Rank movies from highest to lowest relevance."""

    if not movies:
        return []

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            "top_k must be a positive integer."
        )

    ranked_movies = []

    for movie in movies:

        result = calculate_movie_score(
            movie,
            parsed_query
        )

        ranked_movies.append({
            "movie": movie,
            "score": result["final_score"],
            "component_scores": result["component_scores"],
        })

    ranked_movies.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    logger.info(
        "Ranked %s movies; returning top %s.",
        len(ranked_movies),
        min(top_k, len(ranked_movies))
    )

    return ranked_movies[:top_k]


# =====================================================
# 13. RANKING SUMMARY
# =====================================================

def get_ranking_summary(ranked_movies):
    """Create a readable ranking summary."""

    return [
        {
            "title": getattr(
                item["movie"],
                "title",
                "Unknown"
            ),
            "score": item["score"],
            "component_scores": item["component_scores"],
        }
        for item in ranked_movies
    ]
