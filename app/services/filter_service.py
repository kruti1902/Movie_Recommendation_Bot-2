
"""
FeelFlix - Filter Service

Filters retrieved movies according to user preferences.
Supports both SQLAlchemy movie objects and dictionary records.
"""

import logging
import re
from collections.abc import Mapping

from app.services.content_safety_service import validate_category_metadata


logger = logging.getLogger(__name__)


# --------------------------------------------------
# FIELD ACCESS
# --------------------------------------------------

FIELD_ALIASES = {
    "release_year": ("release_year", "year"),
    "language": ("language", "original_language"),
    "runtime": ("runtime", "runtime_minutes"),
    "rating": ("rating", "vote_average"),
    "content_rating": ("content_rating", "certification"),
    "storyline": ("storyline", "overview", "description"),
    "streaming_providers": (
        "streaming_providers",
        "watch_providers",
        "providers",
    ),
}


def get_movie_value(movie, field, default=None):
    """Read a field from either a dictionary or movie object."""

    fields = FIELD_ALIASES.get(field, (field,))

    for name in fields:
        if isinstance(movie, Mapping):
            value = movie.get(name)
        else:
            value = getattr(movie, name, None)

        if value is not None:
            return value

    return default


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_text(value):
    """Normalize text for consistent comparisons."""

    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("_", " ").replace("-", " ")

    return re.sub(r"\s+", " ", value)


def contains_normalized_term(text, term):
    """Match a complete word or phrase, not an arbitrary substring."""

    text = normalize_text(text)
    term = normalize_text(term)

    if not text or not term:
        return False

    pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
    return re.search(pattern, text) is not None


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
    """Safely retrieve a normalized list field."""

    return normalize_list(get_movie_value(movie, field))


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
        value = get_movie_value(movie, field)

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

    return default if value is None else value


def get_first_preference(parsed_query, keys, default=None):
    """Return the first available preference from alternative keys."""

    for key in keys:
        value = get_preference(parsed_query, key)

        if value is not None:
            return value

    return default


# --------------------------------------------------
# LANGUAGE FILTER
# --------------------------------------------------

def matches_language(movie, language):
    """Check whether a movie matches the requested language."""

    if not language:
        return True

    language_aliases = {
        "english": {"english", "en"},
        "hindi": {"hindi", "hi"},
        "french": {"french", "fr"},
        "spanish": {"spanish", "es"},
        "german": {"german", "de"},
        "japanese": {"japanese", "ja"},
        "korean": {"korean", "ko"},
        "chinese": {"chinese", "zh"},
        "tamil": {"tamil", "ta"},
        "telugu": {"telugu", "te"},
        "malayalam": {"malayalam", "ml"},
        "bengali": {"bengali", "bn"},
        "marathi": {"marathi", "mr"},
    }

    requested = normalize_text(language)
    requested_values = language_aliases.get(
        requested, {requested}
    )

    movie_language = get_movie_value(movie, "language")

    if not movie_language:
        return False

    known_languages = set(normalize_list(movie_language))

    return bool(requested_values.intersection(known_languages))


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
        return False

    genre_aliases = {
        "sci fi": {"sci fi", "science fiction"},
        "science fiction": {"sci fi", "science fiction"},
        "rom com": {"rom com", "romantic comedy"},
        "romantic comedy": {"rom com", "romantic comedy"},
    }

    for requested_genre in requested:
        accepted_names = genre_aliases.get(
            requested_genre, {requested_genre}
        )

        if accepted_names.intersection(movie_genres):
            return True

    return False


# --------------------------------------------------
# RELEASE YEAR FILTER
# --------------------------------------------------

def matches_release_year(
    movie,
    release_year=None,
    min_year=None,
    max_year=None,
):
    """Check exact release year or requested year range."""

    if (
        release_year is None
        and min_year is None
        and max_year is None
    ):
        return True

    movie_year = get_movie_value(movie, "release_year")

    if movie_year is None:
        return False

    try:
        movie_year = int(movie_year)

        if release_year is not None:
            if isinstance(release_year, (list, tuple)):
                if len(release_year) != 2:
                    return False

                start_year, end_year = release_year

                if not int(start_year) <= movie_year <= int(end_year):
                    return False

            elif movie_year != int(release_year):
                return False

        if min_year is not None and movie_year < int(min_year):
            return False

        if max_year is not None and movie_year > int(max_year):
            return False

        return True

    except (TypeError, ValueError):
        logger.warning("Invalid release year or movie year.")
        return False


# --------------------------------------------------
# RUNTIME FILTER
# --------------------------------------------------

def matches_runtime(
    movie,
    max_runtime=None,
    min_runtime=None,
    duration_preference=None,
):
    """Check explicit and qualitative movie duration preferences."""

    # Explicit runtime constraints take priority.
    if max_runtime is None and min_runtime is None:
        if duration_preference == "short":
            max_runtime = 100
        elif duration_preference == "long":
            min_runtime = 150
        else:
            return True

    runtime = get_movie_value(movie, "runtime")

    if runtime is None:
        return False

    try:
        runtime = int(runtime)

        if max_runtime is not None and runtime > int(max_runtime):
            return False

        if min_runtime is not None and runtime < int(min_runtime):
            return False

        return True

    except (TypeError, ValueError):
        logger.warning("Invalid runtime or runtime preference.")
        return False


# --------------------------------------------------
# RATING FILTER
# --------------------------------------------------

def matches_rating(movie, min_rating=None, max_rating=None):
    """Check minimum and maximum movie rating."""

    if min_rating is None and max_rating is None:
        return True

    rating = get_movie_value(movie, "rating")

    if rating is None:
        return False

    try:
        rating = float(rating)

        if min_rating is not None and rating < float(min_rating):
            return False

        if max_rating is not None and rating > float(max_rating):
            return False

        return True

    except (TypeError, ValueError):
        logger.warning("Invalid rating or rating preference.")
        return False


# --------------------------------------------------
# TEXT AND METADATA FILTERS
# --------------------------------------------------

def matches_text_field(movie, field, requested_values):
    """Match requested values against a movie text/list field."""

    requested = normalize_list(requested_values)

    if not requested:
        return True

    value = get_movie_value(movie, field)

    # An explicit requirement must be verifiable.
    if value is None:
        return False

    actual_values = normalize_list(value)

    if not actual_values:
        return False

    return any(
        requested_value == actual_value
        or requested_value in actual_value
        or actual_value in requested_value
        for requested_value in requested
        for actual_value in actual_values
    )


def matches_content_rating(movie, content_rating=None):
    """Match the requested movie certificate."""

    if not content_rating:
        return True

    actual = normalize_text(
        get_movie_value(movie, "content_rating")
    )

    if not actual:
        return False

    return actual in normalize_list(content_rating)


def to_boolean(value):
    """Convert common boolean representations to bool."""

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = normalize_text(value)

        if normalized in {"true", "1", "yes", "y"}:
            return True

        if normalized in {"false", "0", "no", "n"}:
            return False

    if isinstance(value, int) and value in (0, 1):
        return bool(value)

    return None


def matches_boolean_preference(movie, field, requested_value):
    """Match a boolean movie field."""

    if requested_value is None:
        return True

    expected = to_boolean(requested_value)
    actual = to_boolean(get_movie_value(movie, field))

    if expected is None:
        return True

    # Explicit boolean preferences require confirmed metadata.
    if actual is None:
        return False

    return actual == expected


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
        get_movie_value(movie, "ending_type")
    )

    is_happy = get_movie_value(movie, "is_happy_ending")

    if requested in {"happy", "happy ending"}:
        if is_happy is not None:
            return matches_boolean_preference(
                movie, "is_happy_ending", True
            )

        # An explicit happy-ending request requires confirmed metadata.
        if ending in {"", "unknown", "none", "null"}:
            return False

        return ending in {
            "happy",
            "happy ending",
            "hopeful",
            "hopeful ending",
            "positive",
        }

    # Missing or unknown ending metadata is not a confirmed mismatch.
    if ending in {"", "unknown", "none", "null"}:
        return True

    ending_aliases = {
        "sad": {"sad", "sad ending", "tragic", "tragic ending"},
        "tragic": {"sad", "sad ending", "tragic", "tragic ending"},
        "bittersweet": {"bittersweet", "mixed"},
        "open": {"open", "open ending"},
        "hopeful": {"hopeful", "hopeful ending", "positive"},
    }

    accepted = ending_aliases.get(requested, {requested})

    return ending in accepted


# --------------------------------------------------
# EMOTIONAL EXPERIENCE FILTERS
# --------------------------------------------------

def matches_experience_compatibility(movie, experiences):
    """Prevent conflicting genres for selected experiences."""

    requested = set(normalize_list(experiences))
    movie_genres = set(get_movie_list(movie, "genres"))

    comforting_experiences = {
        "comforting",
        "healing",
        "peaceful",
        "calming",
        "relaxing",
    }

    if requested.intersection(comforting_experiences):
        if "horror" in movie_genres:
            return False

    return True


def matches_emotional_experiences(movie, experiences):
    """Match desired emotional experiences."""

    requested = normalize_list(experiences)

    if not requested:
        return True

    actual = get_movie_list(movie, "emotional_experiences")

    # Keep untagged movies eligible until emotion tagging is complete.
    if not actual:
        return True

    aliases = {
        "feel good": {"feel good", "feelgood", "uplifting"},
        "heartbreaking": {"heartbreaking", "heart broken"},
        "romantic": {"romantic", "romance"},
    }

    for item in requested:
        accepted = aliases.get(item, {item})

        if accepted.intersection(actual):
            return True

    return False


# --------------------------------------------------
# DESIRED EMOTION FILTER
# --------------------------------------------------

def matches_desired_emotions(movie, emotions):
    """Check whether a movie matches desired emotions."""

    requested = normalize_list(emotions)

    if not requested:
        return True

    actual = (
        get_movie_list(movie, "primary_emotions")
        + get_movie_list(movie, "secondary_emotions")
    )

    # Untagged movies remain eligible while tagging is incomplete.
    if not actual:
        return True

    return any(
        emotion == movie_emotion
        or emotion in movie_emotion
        or movie_emotion in emotion
        for emotion in requested
        for movie_emotion in actual
    )


# --------------------------------------------------
# AVOID FILTER
# --------------------------------------------------

def matches_avoid_preferences(movie, avoid_preferences):
    """
    Exclude movies matching explicit user exclusions.

    Uses structured genre and emotional metadata first, then
    searchable descriptive text. Missing metadata alone does
    not automatically disqualify a movie.
    """

    avoided = normalize_list(avoid_preferences)

    if not avoided:
        return True

    genres = get_movie_list(movie, "genres")

    metadata_fields = (
        "keywords",
        "primary_emotions",
        "secondary_emotions",
        "emotional_experiences",
        "mood_tags",
        "themes",
        "emotional_tone",
        "ending_type",
    )

    metadata = {
        field: get_movie_list(movie, field)
        for field in metadata_fields
    }

    movie_text = get_movie_text(movie)

    genre_aliases = {
        "horror": {"horror", "scary", "frightening"},
        "action": {"action"},
        "romance": {"romance", "romantic"},
        "comedy": {"comedy", "comic"},
        "drama": {"drama"},
        "thriller": {"thriller", "suspense"},
        "documentary": {"documentary"},
        "animation": {"animation", "animated"},
        "war": {"war"},
        "crime": {"crime"},
        "fantasy": {"fantasy"},
        "science fiction": {"science fiction", "sci fi", "sci-fi"},
    }

    ending_aliases = {
        "sad ending": {"sad", "tragic", "sad ending", "tragic ending"},
        "tragic ending": {"sad", "tragic", "sad ending", "tragic ending"},
        "tragic stories": {"sad", "tragic", "sad ending", "tragic ending"},
        "tragic story": {"sad", "tragic", "sad ending", "tragic ending"},
    }

    emotional_aliases = {
        "tragic stories": {"tragic", "heartbreaking", "sadness"},
        "tragic story": {"tragic", "heartbreaking", "sadness"},
        "depressing": {"depressing", "sadness", "melancholic"},
        "heartbreak": {"heartbreak", "heartbreaking"},
    }

    for term in avoided:
        # Match genre names and common genre descriptions.
        for genre, aliases in genre_aliases.items():
            if term in aliases and genre in genres:
                return False

        if term in genres:
            return False

        # Match explicit ending exclusions.
        ending_terms = ending_aliases.get(term, {term})
        actual_endings = set(metadata["ending_type"])

        if actual_endings.intersection(ending_terms):
            return False

        # Match emotional experiences and emotions.
        emotional_terms = emotional_aliases.get(term, {term})

        emotional_values = (
            metadata["primary_emotions"]
            + metadata["secondary_emotions"]
            + metadata["emotional_experiences"]
            + metadata["mood_tags"]
            + metadata["emotional_tone"]
            + metadata["themes"]
        )

        if any(
            contains_normalized_term(actual, requested)
            for requested in emotional_terms
            for actual in emotional_values
        ):
            return False

        # Match keywords and descriptive text.
        searchable_values = (
            metadata["keywords"]
            + metadata["themes"]
        )

        if any(
            contains_normalized_term(value, term)
            for value in searchable_values
        ):
            return False

        if contains_normalized_term(movie_text, term):
            return False

    return True


# --------------------------------------------------
# APPLY ALL FILTERS
# --------------------------------------------------

def matches_content_safety(movie, safety_preferences):
    """Require verified absence for every strictly excluded category."""

    if not isinstance(safety_preferences, dict):
        return True

    if safety_preferences.get("strict") is not True:
        return True

    categories = safety_preferences.get("exclude")

    if not isinstance(categories, list) or not categories:
        return False

    metadata = get_movie_value(movie, "content_safety_metadata")

    if not isinstance(metadata, dict):
        return False

    for category in categories:
        if not isinstance(category, str):
            return False

        category_metadata = metadata.get(category)

        if not isinstance(category_metadata, dict):
            return False

        if category_metadata.get("status") != "reviewed_absent":
            return False

        if validate_category_metadata(
            category,
            category_metadata,
        ):
            return False

    return True


def apply_movie_filters(movies, parsed_query=None):
    """Apply all explicit user preferences to retrieved movies."""

    if not movies:
        return []

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    language = get_preference(parsed_query, "language")
    genres = get_preference(parsed_query, "genres")

    release_year = get_preference(parsed_query, "release_year")

    min_year = get_first_preference(
        parsed_query, ("min_year", "year_from")
    )
    max_year = get_first_preference(
        parsed_query, ("max_year", "year_to")
    )

    max_runtime = get_preference(parsed_query, "max_runtime")
    min_runtime = get_preference(parsed_query, "min_runtime")
    duration_preference = get_preference(
        parsed_query, "duration_preference"
    )

    min_rating = get_preference(parsed_query, "min_rating")
    max_rating = get_preference(parsed_query, "max_rating")

    content_rating = get_preference(parsed_query, "content_rating")
    themes = get_preference(parsed_query, "themes")
    keywords = get_preference(parsed_query, "keywords")

    streaming_providers = get_preference(
        parsed_query, "streaming_providers"
    )

    is_happy_ending = get_first_preference(
        parsed_query, ("is_happy_ending", "happy_ending")
    )

    ending_preference = get_preference(
        parsed_query, "ending_preference"
    )

    experiences = get_first_preference(
        parsed_query,
        ("desired_experiences", "desired_experience"),
    )

    desired_emotions = get_preference(
        parsed_query, "desired_emotions"
    )

    avoid = get_preference(parsed_query, "avoid")
    content_safety = get_preference(parsed_query, "content_safety")

    logger.info("Active movie filters: %s", get_filter_summary(parsed_query))

    rejection_counts = {}
    filtered_movies = []

    checks = [
        ("language", lambda movie: matches_language(movie, language)),
        ("genres", lambda movie: matches_genres(movie, genres)),
        (
            "release_year",
            lambda movie: matches_release_year(
                movie, release_year, min_year, max_year
            ),
        ),
        (
            "runtime",
            lambda movie: matches_runtime(
                movie,
                max_runtime,
                min_runtime,
                duration_preference,
            ),
        ),
        (
            "rating",
            lambda movie: matches_rating(
                movie, min_rating, max_rating
            ),
        ),
        (
            "content_rating",
            lambda movie: matches_content_rating(
                movie, content_rating
            ),
        ),
        (
            "themes",
            lambda movie: matches_text_field(
                movie, "themes", themes
            ),
        ),
        (
            "keywords",
            lambda movie: matches_text_field(
                movie, "keywords", keywords
            ),
        ),
        (
            "streaming_providers",
            lambda movie: matches_text_field(
                movie, "streaming_providers", streaming_providers
            ),
        ),
        (
            "happy_ending",
            lambda movie: matches_boolean_preference(
                movie, "is_happy_ending", is_happy_ending
            ),
        ),
        (
            "ending_preference",
            lambda movie: matches_ending(
                movie, ending_preference
            ),
        ),
        (
            "experience_compatibility",
            lambda movie: matches_experience_compatibility(
                movie, experiences
            ),
        ),
        (
            "avoid",
            lambda movie: matches_avoid_preferences(movie, avoid),
        ),
        (
            "content_safety",
            lambda movie: matches_content_safety(
                movie, content_safety
            ),
        ),
    ]

    for movie in movies:
        rejected = False

        for filter_name, filter_check in checks:
            if not filter_check(movie):
                rejection_counts[filter_name] = (
                    rejection_counts.get(filter_name, 0) + 1
                )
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
        "year_from",
        "year_to",
        "min_year",
        "max_year",
        "max_runtime",
        "min_runtime",
        "duration_preference",
        "min_rating",
        "max_rating",
        "content_rating",
        "themes",
        "keywords",
        "streaming_providers",
        "is_happy_ending",
        "happy_ending",
        "ending_preference",
        "desired_experiences",
        "desired_experience",
        "desired_emotions",
        "avoid",
    ]

    return {
        key: parsed_query[key]
        for key in keys
        if parsed_query.get(key) is not None
    }
