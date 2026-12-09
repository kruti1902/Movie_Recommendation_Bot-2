
"""
FeelFlix - Filter Service

Filters retrieved movies according to user preferences.
"""

import logging
import re


logger = logging.getLogger(__name__)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def normalize_text(value):
    """Normalize text for consistent comparisons."""

    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("_", " ").replace("-", " ")

    return re.sub(r"\s+", " ", value)


def normalize_list(value):
    """Convert strings or collections into normalized lists."""

    if value is None:
        return []

    if isinstance(value, str):
        items = re.split(r"[,|]", value)

    elif isinstance(value, (list, tuple, set)):
        items = []

        for entry in value:
            if entry is not None:
                items.extend(re.split(r"[,|]", str(entry)))

    else:
        return []

    return [
        normalize_text(item)
        for item in items
        if normalize_text(item)
    ]


def get_movie_list(movie, field):
    """Safely retrieve a list field from a movie."""

    value = getattr(movie, field, None)

    return normalize_list(value)


def get_movie_text(movie):
    """Combine available movie information into searchable text."""

    fields = [
        "title",
        "original_title",
        "overview",
        "storyline",
        "tagline",
        "emotional_tone",
        "ending_type",
    ]

    values = []

    for field in fields:
        value = getattr(movie, field, None)

        if value:
            values.append(str(value))

    list_fields = [
        "genres",
        "keywords",
        "primary_emotions",
        "secondary_emotions",
        "emotional_experiences",
        "mood_tags",
        "themes",
    ]

    for field in list_fields:
        values.extend(get_movie_list(movie, field))

    return normalize_text(" ".join(values))


def get_preference(parsed_query, key, default=None):
    """Safely retrieve a preference from parsed query."""

    if not isinstance(parsed_query, dict):
        return default

    value = parsed_query.get(key)

    if value is None:
        return default

    return value


# --------------------------------------------------
# LANGUAGE FILTER
# --------------------------------------------------

def matches_language(movie, language):
    """Check whether a movie matches the requested language."""

    if not language:
        return True

    requested = normalize_text(language)

    movie_languages = [
        getattr(movie, "language", None),
        getattr(movie, "original_language", None),
    ]

    known_languages = [
        normalize_text(value)
        for value in movie_languages
        if value
    ]

    # Unknown language metadata is not treated as a mismatch.
    if not known_languages:
        return True

    return any(
        requested == value
        or requested in value
        or value in requested
        for value in known_languages
    )


# --------------------------------------------------
# GENRE FILTER
# --------------------------------------------------

def matches_genres(movie, requested_genres):
    """Check whether a movie matches requested genres."""

    requested = normalize_list(requested_genres)

    if not requested:
        return True

    movie_genres = get_movie_list(movie, "genres")

    if not movie_genres:
        return True

    return any(
        requested_genre == movie_genre
        or requested_genre in movie_genre
        or movie_genre in requested_genre
        for requested_genre in requested
        for movie_genre in movie_genres
    )


# --------------------------------------------------
# RELEASE YEAR FILTER
# --------------------------------------------------

def matches_release_year(
    movie,
    release_year=None,
    min_year=None,
    max_year=None,
):
    """Check the requested release year or year range."""

    movie_year = getattr(movie, "release_year", None)

    if movie_year is None:
        return True

    try:
        movie_year = int(movie_year)

        if release_year is not None:

            if isinstance(release_year, (list, tuple)):

                if len(release_year) != 2:
                    return True

                start_year, end_year = release_year

                if not (
                    int(start_year)
                    <= movie_year
                    <= int(end_year)
                ):
                    return False

            elif movie_year != int(release_year):
                return False

        if min_year is not None:
            if movie_year < int(min_year):
                return False

        if max_year is not None:
            if movie_year > int(max_year):
                return False

        return True

    except (TypeError, ValueError):
        logger.warning("Invalid release year preference.")
        return True


# --------------------------------------------------
# RUNTIME FILTER
# --------------------------------------------------

def matches_runtime(
    movie,
    max_runtime=None,
    min_runtime=None,
):
    """Check movie duration preferences."""

    runtime = getattr(movie, "runtime", None)

    if runtime is None:
        return True

    try:
        runtime = int(runtime)

        if max_runtime is not None:
            if runtime > int(max_runtime):
                return False

        if min_runtime is not None:
            if runtime < int(min_runtime):
                return False

        return True

    except (TypeError, ValueError):
        logger.warning("Invalid runtime preference.")
        return True


# --------------------------------------------------
# RATING FILTER
# --------------------------------------------------

def matches_rating(movie, min_rating=None, max_rating=None):
    """Check minimum and maximum movie rating."""

    if min_rating is None and max_rating is None:
        return True

    rating = getattr(movie, "rating", None)

    # Preserve the existing policy: missing metadata is not a mismatch.
    if rating is None:
        return True

    try:
        rating = float(rating)

        if min_rating is not None and rating < float(min_rating):
            return False

        if max_rating is not None and rating > float(max_rating):
            return False

        return True

    except (TypeError, ValueError):
        logger.warning("Invalid rating preference.")
        return True


# --------------------------------------------------
# ADDITIONAL METADATA FILTERS
# --------------------------------------------------

def matches_text_field(movie, field, requested_values):
    """Match one or more requested values against a movie text/list field."""

    requested = normalize_list(requested_values)
    if not requested:
        return True

    value = getattr(movie, field, None)
    if value is None:
        return True

    actual_values = normalize_list(value)
    if not actual_values:
        actual_values = [normalize_text(value)]

    return any(
        requested_value == actual_value
        or requested_value in actual_value
        or actual_value in requested_value
        for requested_value in requested
        for actual_value in actual_values
    )


def matches_content_rating(movie, content_rating=None):
    """Match the requested content certificate/rating."""

    if not content_rating:
        return True

    actual = normalize_text(getattr(movie, "content_rating", None))
    if not actual:
        return True

    requested_values = normalize_list(content_rating)
    return any(
        requested == actual
        or requested in actual
        for requested in requested_values
    )


def matches_boolean_preference(movie, field, requested_value):
    """Match a boolean movie field when the user explicitly requests it."""

    if requested_value is None:
        return True

    actual = getattr(movie, field, None)
    if actual is None:
        return True

    if isinstance(actual, str):
        normalized = normalize_text(actual)
        if normalized in {"true", "1", "yes", "y"}:
            actual = True
        elif normalized in {"false", "0", "no", "n"}:
            actual = False
        else:
            return True

    return bool(actual) is bool(requested_value)


# --------------------------------------------------
# ENDING FILTER
# --------------------------------------------------

def matches_ending(movie, ending_preference=None):
    """Check the requested movie ending."""

    if not ending_preference:
        return True

    requested = normalize_text(ending_preference)

    if requested in {"any", "unknown"}:
        return True

    ending = normalize_text(
        getattr(movie, "ending_type", None)
    )

    is_happy_ending = getattr(
        movie,
        "is_happy_ending",
        None,
    )

    # Use the explicit boolean field when the user
    # specifically requests a happy ending.
    if requested in {"happy", "happy ending"}:

        if is_happy_ending is not None:
            return is_happy_ending is True

        if not ending:
            return True

        return ending in {
            "happy",
            "happy ending",
            "hopeful",
            "positive",
        }

    if not ending:
        return True

    ending_aliases = {
        "sad": {"sad", "tragic", "tragic ending"},
        "tragic": {"sad", "tragic", "tragic ending"},
        "bittersweet": {"bittersweet", "mixed"},
        "open": {"open", "open ending"},
        "hopeful": {"hopeful", "hopeful ending", "positive"},
    }

    accepted_endings = ending_aliases.get(
        requested,
        {requested},
    )

    return ending in accepted_endings


# --------------------------------------------------
# EMOTIONAL EXPERIENCE FILTER
# --------------------------------------------------

def matches_emotional_experience(movie, experiences):
    """Check whether a movie matches desired experiences."""

    requested = normalize_list(experiences)

    if not requested:
        return True

    movie_experiences = get_movie_list(
        movie,
        "emotional_experiences",
    )

    # Untagged movies remain eligible until emotion tagging
    # has been completed.
    if not movie_experiences:
        return True

    return any(
        experience == movie_experience
        for experience in requested
        for movie_experience in movie_experiences
    )


# --------------------------------------------------
# DESIRED EMOTION FILTER
# --------------------------------------------------

def matches_desired_emotions(movie, emotions):
    """Check whether a movie matches desired emotions."""

    requested = normalize_list(emotions)

    if not requested:
        return True

    movie_emotions = (
        get_movie_list(movie, "primary_emotions")
        + get_movie_list(movie, "secondary_emotions")
    )

    # Keep untagged movies eligible until tagging is complete.
    if not movie_emotions:
        return True

    return any(
        emotion == movie_emotion
        or emotion in movie_emotion
        or movie_emotion in emotion
        for emotion in requested
        for movie_emotion in movie_emotions
    )


# --------------------------------------------------
# AVOID FILTER
# --------------------------------------------------

def matches_avoid_preferences(movie, avoid_preferences):
    """Exclude movies containing explicitly avoided terms."""

    avoided = normalize_list(avoid_preferences)

    if not avoided:
        return True

    movie_text = get_movie_text(movie)

    return not any(
        term in movie_text
        for term in avoided
    )


# --------------------------------------------------
# APPLY ALL FILTERS
# --------------------------------------------------

def apply_movie_filters(movies, parsed_query=None):
    """
    Apply user preferences to retrieved movies.

    Logs exactly which filter rejects each movie.
    Existing filtering rules are preserved.
    """

    if not movies:
        return []

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    language = get_preference(parsed_query, "language")
    genres = get_preference(parsed_query, "genres")
    release_year = get_preference(parsed_query, "release_year")
    min_year = get_preference(parsed_query, "min_year")
    max_year = get_preference(parsed_query, "max_year")
    max_runtime = get_preference(parsed_query, "max_runtime")
    min_runtime = get_preference(parsed_query, "min_runtime")
    min_rating = get_preference(parsed_query, "min_rating")
    max_rating = get_preference(parsed_query, "max_rating")
    content_rating = get_preference(parsed_query, "content_rating")
    themes = get_preference(parsed_query, "themes")
    keywords = get_preference(parsed_query, "keywords")
    streaming_providers = get_preference(
        parsed_query, "streaming_providers"
    )
    is_happy_ending = get_preference(
        parsed_query, "is_happy_ending"
    )
    ending_preference = get_preference(
        parsed_query, "ending_preference"
    )

    experiences = get_preference(
        parsed_query, "desired_experiences"
    )

    if not experiences:
        experiences = get_preference(
            parsed_query, "desired_experience"
        )

    desired_emotions = get_preference(
        parsed_query, "desired_emotions"
    )
    avoid = get_preference(parsed_query, "avoid")

    logger.info("Active movie filters: %s", get_filter_summary(parsed_query))

    rejection_counts = {
        "language": 0,
        "genres": 0,
        "release_year": 0,
        "runtime": 0,
        "rating": 0,
        "content_rating": 0,
        "themes": 0,
        "keywords": 0,
        "streaming_providers": 0,
        "happy_ending_boolean": 0,
        "ending_preference": 0,
        "emotional_experience": 0,
        "desired_emotions": 0,
        "avoid": 0,
    }

    filtered_movies = []

    for movie in movies:

        checks = [
            ("language", lambda: matches_language(movie, language)),
            ("genres", lambda: matches_genres(movie, genres)),
            (
                "release_year",
                lambda: matches_release_year(
                    movie, release_year, min_year, max_year
                ),
            ),
            (
                "runtime",
                lambda: matches_runtime(
                    movie, max_runtime, min_runtime
                ),
            ),
            (
                "rating",
                lambda: matches_rating(
                    movie, min_rating, max_rating
                ),
            ),
            (
                "content_rating",
                lambda: matches_content_rating(
                    movie, content_rating
                ),
            ),
            (
                "themes",
                lambda: matches_text_field(movie, "themes", themes),
            ),
            (
                "keywords",
                lambda: matches_text_field(
                    movie, "keywords", keywords
                ),
            ),
            (
                "streaming_providers",
                lambda: matches_text_field(
                    movie, "streaming_providers", streaming_providers
                ),
            ),
            (
                "happy_ending_boolean",
                lambda: matches_boolean_preference(
                    movie, "is_happy_ending", is_happy_ending
                ),
            ),
            (
                "ending_preference",
                lambda: matches_ending(movie, ending_preference),
            ),
            (
                "emotional_experience",
                lambda: matches_emotional_experience(
                    movie, experiences
                ),
            ),
            (
                "desired_emotions",
                lambda: matches_desired_emotions(
                    movie, desired_emotions
                ),
            ),
            (
                "avoid",
                lambda: matches_avoid_preferences(movie, avoid),
            ),
        ]

        rejected = False

        for filter_name, filter_check in checks:
            if not filter_check():
                rejection_counts[filter_name] += 1
                rejected = True
                break

        if not rejected:
            filtered_movies.append(movie)

    logger.info(
        "Movie filtering completed: %s -> %s",
        len(movies),
        len(filtered_movies),
    )

    logger.info(
        "Movie filter rejection breakdown: %s",
        rejection_counts,
    )

    return filtered_movies


# --------------------------------------------------
# FILTER SUMMARY
# --------------------------------------------------

def get_filter_summary(parsed_query):
    """Return a readable summary of active filters."""

    if not isinstance(parsed_query, dict):
        return {}

    keys = [
        "language",
        "genres",
        "release_year",
        "min_year",
        "max_year",
        "max_runtime",
        "min_runtime",
        "min_rating",
        "max_rating",
        "content_rating",
        "themes",
        "keywords",
        "streaming_providers",
        "is_happy_ending",
        "ending_preference",
        "desired_experiences",
        "desired_emotions",
        "desired_experience",
        "avoid",
    ]

    return {
        key: parsed_query[key]
        for key in keys
        if parsed_query.get(key) is not None
    }
