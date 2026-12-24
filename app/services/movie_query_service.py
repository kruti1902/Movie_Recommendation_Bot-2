
"""
FeelFlix - Movie Query Service

Provides database-grounded movie search, movie details,
metadata filtering, comparisons, sorting and statistics.

This service is independent of the emotion-aware
recommendation pipeline.
"""

import logging
import re
from datetime import date, datetime

from sqlalchemy import func, or_, case, and_

from app.models import Movie


logger = logging.getLogger(__name__)


# ============================================================
# 1. FIELD CONFIGURATION
# ============================================================

LIST_FIELDS = {
    "genres",
    "keywords",
    "primary_emotions",
    "secondary_emotions",
    "emotional_experiences",
    "mood_tags",
    "themes",
    "streaming_providers",
}

TEXT_FIELDS = {
    "title",
    "original_title",
    "overview",
    "storyline",
    "tagline",
    "language",
    "original_language",
    "content_rating",
    "emotional_tone",
    "ending_type",
    "streaming_region",
    "data_source",
}

NUMERIC_FIELDS = {
    "release_year",
    "runtime",
    "rating",
    "vote_count",
    "popularity",
    "emotional_intensity",
}

SORTABLE_FIELDS = {
    "title",
    "release_year",
    "runtime",
    "rating",
    "vote_count",
    "popularity",
    "emotional_intensity",
    "created_at",
}

SERIALIZED_FIELDS = [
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
    "primary_emotions",
    "secondary_emotions",
    "emotional_experiences",
    "mood_tags",
    "emotional_intensity",
    "emotional_tone",
    "themes",
    "ending_type",
    "is_happy_ending",
    "rating",
    "vote_count",
    "popularity",
    "tmdb_id",
    "poster_path",
    "backdrop_path",
    "streaming_providers",
    "streaming_region",
    "streaming_checked_at",
    "data_source",
    "created_at",
    "updated_at",
]


# ============================================================
# 1.1 KNOWN MOVIE GENRES
# ============================================================

# The dataset sometimes stores multiple genres inside
# one string, for example:
# ["Thriller Action Drama History"]
#
# This list allows us to identify individual genres.

KNOWN_GENRES = {
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "family",
    "fantasy",
    "history",
    "horror",
    "music",
    "mystery",
    "romance",
    "science fiction",
    "sci fi",
    "tv movie",
    "foreign",
    "thriller",
    "war",
    "western",
    "film noir",
    "biography",
    "musical",
    "sports",
}

# Match longer genre names before shorter ones.
# This helps preserve multi-word genre names.
SORTED_GENRES = sorted(
    KNOWN_GENRES,
    key=len,
    reverse=True,
)

GENRE_PATTERN = re.compile(
    r"(?<!\w)("
    + "|".join(
        re.escape(genre)
        for genre in SORTED_GENRES
    )
    + r")(?!\w)",
    flags=re.IGNORECASE,
)


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_text(value):
    """Normalize text for consistent comparisons."""

    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("_", " ").replace("-", " ")

    return re.sub(r"\s+", " ", value)


# Common language names and ISO-style codes used by movie metadata.
LANGUAGE_ALIASES = {
    "english": "en",
    "hindi": "hi",
    "french": "fr",
    "spanish": "es",
    "german": "de",
    "japanese": "ja",
    "italian": "it",
    "korean": "ko",
    "russian": "ru",
    "portuguese": "pt",
    "danish": "da",
    "chinese": "zh",
    "mandarin": "zh",
    "tamil": "ta",
    "telugu": "te",
    "malayalam": "ml",
    "kannada": "kn",
}


def normalize_language(value):
    """Normalize a language name or code to the dataset's common code."""

    normalized = normalize_text(value)
    return LANGUAGE_ALIASES.get(normalized, normalized)


def normalize_list(value):
    """Convert a string or collection into a normalized list."""

    if value is None:
        return []

    if isinstance(value, str):
        values = re.split(r"[,|]", value)

    elif isinstance(value, (list, tuple, set)):
        values = []

        for item in value:
            if item is not None:
                if isinstance(item, str):
                    values.extend(re.split(r"[,|]", item))
                else:
                    values.append(str(item))

    else:
        return []

    return [
        normalize_text(item)
        for item in values
        if normalize_text(item)
    ]


def extract_individual_genres(value):
    """
    Extract individual genres from database genre values.

    Examples:

        ["Thriller Action Drama History"]

        becomes:

        ["thriller", "action", "drama", "history"]

        ["Comedy Romance"]

        becomes:

        ["comedy", "romance"]

    Unknown genre values are ignored rather than
    incorrectly counted as individual genres.
    """

    normalized_values = normalize_list(value)

    extracted_genres = set()

    for genre_value in normalized_values:

        matches = GENRE_PATTERN.findall(genre_value)

        for genre in matches:

            normalized_genre = normalize_text(genre)

            # Normalize equivalent genre labels.
            if normalized_genre == "sci fi":
                normalized_genre = "science fiction"

            extracted_genres.add(normalized_genre)

    return extracted_genres


def serialize_value(value):
    """Convert database values into JSON-compatible values."""

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, list):
        return [serialize_value(item) for item in value]

    if isinstance(value, dict):
        return {
            str(key): serialize_value(item)
            for key, item in value.items()
        }

    return value


def serialize_movie(movie):
    """Serialize all supported movie metadata."""

    if movie is None:
        return None

    result = {}

    for field in SERIALIZED_FIELDS:
        result[field] = serialize_value(
            getattr(movie, field, None)
        )

    return result


def get_movie_field(movie, field):
    """Safely retrieve a movie field."""

    return getattr(movie, field, None)


# ============================================================
# 3. MOVIE SEARCH
# ============================================================

def search_movies(
    db,
    search_text=None,
    limit=20,
):
    """
    Search database movies with relevance-based ordering.

    Priority:
    1. Exact title
    2. Exact original title
    3. Title starts with search text
    4. Original title starts with search text
    5. Title contains search text
    6. Original title contains search text
    7. Description/storyline matches
    """

    if db is None:
        raise ValueError("A database session is required.")

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100.")

    query = db.query(Movie)

    if search_text and search_text.strip():

        term = search_text.strip()
        search_term = f"%{term}%"
        starts_term = f"{term}%"

        title_exact = func.lower(Movie.title) == term.lower()
        original_exact = func.lower(Movie.original_title) == term.lower()

        title_starts = Movie.title.ilike(starts_term)
        original_starts = Movie.original_title.ilike(starts_term)

        title_contains = Movie.title.ilike(search_term)
        original_contains = Movie.original_title.ilike(search_term)

        description_match = or_(
            Movie.overview.ilike(search_term),
            Movie.storyline.ilike(search_term),
            Movie.tagline.ilike(search_term),
        )

        query = query.filter(
            or_(
                title_contains,
                original_contains,
                description_match,
            )
        )

        relevance = case(
            (title_exact, 0),
            (original_exact, 1),
            (title_starts, 2),
            (original_starts, 3),
            (title_contains, 4),
            (original_contains, 5),
            else_=6,
        )

        query = query.order_by(
            relevance.asc(),
            Movie.rating.desc().nullslast(),
            Movie.vote_count.desc().nullslast(),
            Movie.popularity.desc().nullslast(),
            Movie.title.asc(),
        )

    else:
        query = query.order_by(
            Movie.rating.desc().nullslast(),
            Movie.vote_count.desc().nullslast(),
            Movie.title.asc(),
        )

    movies = query.limit(limit).all()

    logger.info(
        "Movie search completed. Search: %s, Results: %s",
        search_text,
        len(movies),
    )

    return [serialize_movie(movie) for movie in movies]


# ============================================================
# 4. MOVIE DETAILS
# ============================================================

def get_movie_details(db, title):
    """
    Retrieve complete database details for a movie.

    Prefers exact title matches before partial matches.
    """

    if db is None:
        raise ValueError("A database session is required.")

    if not title or not title.strip():
        raise ValueError("Movie title is required.")

    search_title = title.strip()

    exact_match = (
        db.query(Movie)
        .filter(
            func.lower(Movie.title) == search_title.lower()
        )
        .order_by(
            (func.lower(Movie.data_source) == "tmdb").desc(),
            Movie.vote_count.desc().nullslast(),
            Movie.rating.desc().nullslast(),
            Movie.release_year.desc().nullslast(),
            Movie.id.asc(),
        )
        .first()
    )

    if exact_match:
        return serialize_movie(exact_match)

    original_match = (
        db.query(Movie)
        .filter(
            func.lower(Movie.original_title)
            == search_title.lower()
        )
        .first()
    )

    if original_match:
        return serialize_movie(original_match)

    partial_matches = (
        db.query(Movie)
        .filter(
            or_(
                Movie.title.ilike(f"%{search_title}%"),
                Movie.original_title.ilike(f"%{search_title}%"),
            )
        )
        .order_by(Movie.title.asc())
        .limit(10)
        .all()
    )

    if not partial_matches:
        return None

    if len(partial_matches) == 1:
        return serialize_movie(partial_matches[0])

    return {
        "multiple_matches": True,
        "matches": [
            serialize_movie(movie)
            for movie in partial_matches
        ],
    }


# ============================================================
# 5. LIST-FIELD FILTERING
# ============================================================

def matches_list_filter(movie, field, requested_values):
    """Check whether a movie matches a list-based preference."""

    requested = normalize_list(requested_values)

    if not requested:
        return True

    if field == "genres":
        requested_genres = set()

        for value in requested:
            requested_genres.update(
                extract_individual_genres(value)
            )

        movie_genres = extract_individual_genres(
            get_movie_field(movie, field)
        )

        if not requested_genres or not movie_genres:
            return False

        # All explicitly requested genres must be present.
        return requested_genres.issubset(movie_genres)

    movie_values = normalize_list(
        get_movie_field(movie, field)
    )

    if not movie_values:
        return False

    return any(
        requested_value == movie_value
        or requested_value in movie_value
        or movie_value in requested_value
        for requested_value in requested
        for movie_value in movie_values
    )



def apply_list_filters(movies, filters):
    """Apply filters to JSON/list-based movie fields."""

    result = []

    for movie in movies:

        matched = True

        for field in LIST_FIELDS:

            requested = filters.get(field)

            if requested is None:
                continue

            if not matches_list_filter(
                movie,
                field,
                requested,
            ):
                matched = False
                break

        if matched:
            result.append(movie)

    return result


# ============================================================
# 6. DATABASE MOVIE FILTERING
# ============================================================

def _build_keyset_condition(
    sort_column,
    sort_order,
    last_value,
    last_id,
):
    """
    Build a keyset cursor condition matching:
        sort_column ASC/DESC NULLS LAST, id ASC
    """

    next_id = Movie.id > last_id

    # Once the cursor reaches NULL values, only later NULL
    # records with a greater ID can follow it.
    if last_value is None:
        return and_(
            sort_column.is_(None),
            next_id,
        )

    same_value_later_id = and_(
        sort_column == last_value,
        next_id,
    )

    if sort_order == "desc":
        return or_(
            sort_column < last_value,
            sort_column.is_(None),
            same_value_later_id,
        )

    return or_(
        sort_column > last_value,
        sort_column.is_(None),
        same_value_later_id,
    )


def query_movies(
    db,
    filters=None,
    search_text=None,
    sort_by="rating",
    sort_order="desc",
    limit=20,
):
    """
    Search and filter movies using actual database fields.

    Supported filters include:

        language
        original_language
        genres
        keywords
        primary_emotions
        secondary_emotions
        emotional_experiences
        mood_tags
        themes
        streaming_providers
        release_year
        min_year
        max_year
        runtime
        min_runtime
        max_runtime
        rating
        min_rating
        max_rating
        vote_count
        min_vote_count
        max_vote_count
        popularity
        min_popularity
        max_popularity
        emotional_intensity
        min_emotional_intensity
        max_emotional_intensity
        content_rating
        emotional_tone
        ending_type
        is_happy_ending
        streaming_region
        data_source

    Missing metadata does not count as a match for an
    explicitly requested filter.
    """

    if db is None:
        raise ValueError("A database session is required.")

    if not isinstance(filters, dict):
        filters = {}

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100.")

    query = db.query(Movie)

    # --------------------------------------------------------
    # TEXT SEARCH
    # --------------------------------------------------------

    if search_text and search_text.strip():

        search_term = f"%{search_text.strip()}%"

        query = query.filter(
            or_(
                Movie.title.ilike(search_term),
                Movie.original_title.ilike(search_term),
                Movie.overview.ilike(search_term),
                Movie.storyline.ilike(search_term),
                Movie.tagline.ilike(search_term),
            )
        )

    # --------------------------------------------------------
    # EXACT TEXT FILTERS
    # --------------------------------------------------------

    exact_text_fields = [
        "language",
        "original_language",
        "content_rating",
        "emotional_tone",
        "ending_type",
        "streaming_region",
        "data_source",
    ]

    for field in exact_text_fields:

        value = filters.get(field)

        if value is None or value == "":
            continue

        column = getattr(Movie, field)

        normalized_value = (
            normalize_language(value)
            if field in {"language", "original_language"}
            else normalize_text(value)
        )

        # Language metadata is commonly stored as short codes (for
        # example, "en") while users naturally request "English".
        query = query.filter(
            func.lower(column) == normalized_value
        )

    # --------------------------------------------------------
    # NUMERIC EXACT FILTERS
    # --------------------------------------------------------

    exact_numeric_fields = [
        "release_year",
        "runtime",
        "rating",
        "vote_count",
        "popularity",
        "emotional_intensity",
    ]

    for field in exact_numeric_fields:

        value = filters.get(field)

        if value is None:
            continue

        column = getattr(Movie, field)

        try:
            query = query.filter(column == float(value))

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numeric filter for {field}."
            )

    # --------------------------------------------------------
    # NUMERIC RANGE FILTERS
    # --------------------------------------------------------

    range_fields = {
        "release_year": ("min_year", "max_year"),
        "runtime": ("min_runtime", "max_runtime"),
        "rating": ("min_rating", "max_rating"),
        "vote_count": ("min_vote_count", "max_vote_count"),
        "popularity": ("min_popularity", "max_popularity"),
        "emotional_intensity": (
            "min_emotional_intensity",
            "max_emotional_intensity",
        ),
    }

    for field, (minimum_key, maximum_key) in range_fields.items():

        column = getattr(Movie, field)

        minimum = filters.get(minimum_key)
        maximum = filters.get(maximum_key)

        try:

            if minimum is not None:
                query = query.filter(
                    column >= float(minimum)
                )

            if maximum is not None:
                query = query.filter(
                    column <= float(maximum)
                )

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid range filter for {field}."
            )

    # --------------------------------------------------------
    # BOOLEAN FILTERS
    # --------------------------------------------------------

    happy_ending = filters.get("is_happy_ending")

    if happy_ending is not None:

        if isinstance(happy_ending, str):

            normalized = normalize_text(happy_ending)

            if normalized in {"true", "yes", "1", "happy"}:
                happy_ending = True

            elif normalized in {"false", "no", "0", "sad"}:
                happy_ending = False

            else:
                raise ValueError(
                    "is_happy_ending must be true or false."
                )

        if not isinstance(happy_ending, bool):
            raise ValueError(
                "is_happy_ending must be a boolean."
            )

        query = query.filter(
            Movie.is_happy_ending == happy_ending
        )

    # --------------------------------------------------------
    # SORTING
    # --------------------------------------------------------

    if sort_by not in SORTABLE_FIELDS:
        raise ValueError(
            f"Unsupported sort field: {sort_by}"
        )

    if sort_order not in {"asc", "desc"}:
        raise ValueError(
            "sort_order must be 'asc' or 'desc'."
        )

    sort_column = getattr(Movie, sort_by)

    if sort_order == "desc":
        query = query.order_by(
            sort_column.desc().nullslast(),
            Movie.id.asc(),
        )
    else:
        query = query.order_by(
            sort_column.asc().nullslast(),
            Movie.id.asc(),
        )

    # --------------------------------------------------------
    # KEYSET-PAGINATED FULL-CORPUS RETRIEVAL
    # --------------------------------------------------------

    # Continue from the last sort value and ID instead of
    # repeatedly skipping previously scanned database rows.
    batch_size = max(100, min(limit * 10, 500))
    total_candidates_scanned = 0
    filtered_movies = []

    last_value = None
    last_id = None
    has_cursor = False

    while len(filtered_movies) < limit:

        batch_query = query

        if has_cursor:
            cursor_condition = _build_keyset_condition(
                sort_column=sort_column,
                sort_order=sort_order,
                last_value=last_value,
                last_id=last_id,
            )

            batch_query = batch_query.filter(cursor_condition)

        batch = (
            batch_query
            .limit(batch_size)
            .all()
        )

        if not batch:
            break

        total_candidates_scanned += len(batch)

        # Save the final record's position before filtering.
        # This ensures no database records are skipped when
        # some records fail the Python metadata filters.
        last_movie = batch[-1]
        last_value = getattr(last_movie, sort_by)
        last_id = last_movie.id
        has_cursor = True

        batch_matches = apply_list_filters(
            batch,
            filters,
        )

        filtered_movies.extend(batch_matches)

        if len(batch) < batch_size:
            break

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    filtered_movies = filtered_movies[:limit]

    logger.info(
        "Database movie query completed. Candidates scanned: %s, Results: %s",
        total_candidates_scanned,
        len(filtered_movies),
    )

    return {
        "success": True,
        "total_candidates": total_candidates_scanned,
        "total_results": len(filtered_movies),
        "filters_applied": {
            key: value
            for key, value in filters.items()
            if value is not None
        },
        "movies": [
            serialize_movie(movie)
            for movie in filtered_movies
        ],
    }


# ============================================================
# 7. MOVIE COMPARISON
# ============================================================

def compare_movies(db, titles):
    """
    Retrieve database records for comparing multiple movies.
    """

    if db is None:
        raise ValueError("A database session is required.")

    if not isinstance(titles, (list, tuple)):
        raise ValueError("Titles must be provided as a list.")

    titles = [
        title.strip()
        for title in titles
        if isinstance(title, str) and title.strip()
    ]

    if len(titles) < 2:
        raise ValueError(
            "At least two movie titles are required."
        )

    if len(titles) > 5:
        raise ValueError(
            "A maximum of five movies can be compared."
        )

    comparison = []

    for title in titles:

        movie = get_movie_details(db, title)

        comparison.append({
            "requested_title": title,
            "movie": movie,
            "found": movie is not None
            and not movie.get("multiple_matches", False),
        })

    return {
        "success": True,
        "total_requested": len(titles),
        "movies": comparison,
    }


# ============================================================
# 8. DATABASE STATISTICS
# ============================================================

def get_database_statistics(db):
    """
    Return factual statistics from the movie database.
    """

    if db is None:
        raise ValueError("A database session is required.")

    total_movies = db.query(
        func.count(Movie.id)
    ).scalar() or 0

    average_rating = db.query(
        func.avg(Movie.rating)
    ).scalar()

    average_runtime = db.query(
        func.avg(Movie.runtime)
    ).scalar()

    highest_rating = db.query(
        func.max(Movie.rating)
    ).scalar()

    lowest_rating = db.query(
        func.min(Movie.rating)
    ).scalar()

    earliest_year = db.query(
        func.min(Movie.release_year)
    ).scalar()

    latest_year = db.query(
        func.max(Movie.release_year)
    ).scalar()

    movies_with_embeddings = db.query(
        func.count(Movie.id)
    ).filter(
        Movie.embedding.isnot(None)
    ).scalar() or 0

    movies_with_emotions = db.query(
        func.count(Movie.id)
    ).filter(
        Movie.primary_emotions.isnot(None)
    ).scalar() or 0

    language_rows = (
        db.query(
            Movie.language,
            func.count(Movie.id),
        )
        .group_by(Movie.language)
        .order_by(func.count(Movie.id).desc())
        .all()
    )

    genre_rows = (
        db.query(Movie.genres)
        .filter(Movie.genres.isnot(None))
        .all()
    )

    # Count individual genres instead of combined
    # genre strings.
    genre_counts = {}

    for (genres,) in genre_rows:

        individual_genres = extract_individual_genres(
            genres
        )

        for genre in individual_genres:

            genre_counts[genre] = (
                genre_counts.get(genre, 0) + 1
            )

    return {
        "success": True,
        "total_movies": total_movies,
        "average_rating": (
            round(float(average_rating), 2)
            if average_rating is not None
            else None
        ),
        "average_runtime_minutes": (
            round(float(average_runtime), 2)
            if average_runtime is not None
            else None
        ),
        "highest_rating": (
            float(highest_rating)
            if highest_rating is not None
            else None
        ),
        "lowest_rating": (
            float(lowest_rating)
            if lowest_rating is not None
            else None
        ),
        "earliest_release_year": earliest_year,
        "latest_release_year": latest_year,
        "movies_with_embeddings": movies_with_embeddings,
        "movies_with_emotion_tags": movies_with_emotions,
        "language_distribution": [
            {
                "language": language or "Unknown",
                "count": count,
            }
            for language, count in language_rows
        ],
        "genre_distribution": genre_counts,
    }


# ============================================================
# 9. MODULE TEST
# ============================================================

if __name__ == "__main__":

    import json

    from app.db import SessionLocal

    db = SessionLocal()

    try:

        print("\n========== FEELFLIX MOVIE QUERY TEST ==========")

        statistics = get_database_statistics(db)

        print("\nDATABASE STATISTICS:")
        print(json.dumps(statistics, indent=2, default=str))

        print("\nMOVIE SEARCH:")

        results = search_movies(
            db=db,
            search_text="Airlift",
            limit=5,
        )

        print(json.dumps(results, indent=2, default=str))

        print("\nMOVIE DETAILS:")

        details = get_movie_details(
            db=db,
            title="Airlift",
        )

        print(json.dumps(details, indent=2, default=str))

        print("\n================================================")

    finally:
        db.close()