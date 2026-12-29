
"""
FeelFlix - Retrieval Service

Retrieves semantically similar movies from PostgreSQL
using pgvector cosine distance and combines them with
structured metadata retrieval and hybrid ML reranking.
"""

import logging
import re
import unicodedata
import time
from copy import deepcopy
from datetime import datetime

from sqlalchemy import or_, text

from app.db import get_db
from app.models import Movie
from app.services.embedding_service import generate_query_embedding
from app.services.content_safety_service import validate_category_metadata
from app.ml.hybrid_recommender import HybridMovieRecommender
from app.ml.index_manager import get_hybrid_recommender

logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEFAULT_RESULT_LIMIT = 20
MAX_RESULT_LIMIT = 300

CANDIDATE_MULTIPLIER = 2
MIN_CANDIDATE_LIMIT = 20
MAX_CANDIDATE_LIMIT = 300


def get_candidate_limit(limit):
    """
    Calculate a bounded candidate pool for hybrid ML.

    Examples:
        limit=5   -> 20 candidates
        limit=10  -> 20 candidates
        limit=30  -> 60 candidates
        limit=100 -> 100 candidates
    """

    return min(
        max(
            limit * CANDIDATE_MULTIPLIER,
            MIN_CANDIDATE_LIMIT,
        ),
        MAX_CANDIDATE_LIMIT,
    )


# --------------------------------------------------
# LANGUAGE NORMALIZATION
# --------------------------------------------------

LANGUAGE_CODES = {
    "hindi": ("hi", "hindi"),
    "english": ("en", "english"),
    "tamil": ("ta", "tamil"),
    "telugu": ("te", "telugu"),
    "malayalam": ("ml", "malayalam"),
    "kannada": ("kn", "kannada"),
    "bengali": ("bn", "bengali"),
    "marathi": ("mr", "marathi"),
    "punjabi": ("pa", "punjabi"),
    "japanese": ("ja", "japanese"),
    "korean": ("ko", "korean"),
    "french": ("fr", "french"),
    "spanish": ("es", "spanish"),
    "german": ("de", "german"),
    "chinese": ("zh", "cn", "chinese"),
    "italian": ("it", "italian"),
    "portuguese": ("pt", "portuguese"),
    "russian": ("ru", "russian"),
}


def normalize_language(language):
    """Convert language names into database language codes."""

    if not isinstance(language, str):
        return None

    language = language.strip().lower()

    if not language:
        return None

    for name, codes in LANGUAGE_CODES.items():
        if language == name or language in codes:
            return codes

    return (language,)


# --------------------------------------------------
# DUPLICATE DETECTION
# --------------------------------------------------

def normalize_movie_title(title):
    """Normalize a movie title for duplicate detection."""

    if not isinstance(title, str):
        return ""

    title = unicodedata.normalize("NFKC", title)
    title = title.casefold()

    title = re.sub(r"[^\w\s]", " ", title)
    title = re.sub(r"\s+", " ", title).strip()

    return title


def get_movie_value(movie, field):
    """Read a field from either a dictionary or ORM object."""

    if isinstance(movie, dict):
        return movie.get(field)

    return getattr(movie, field, None)


def exclude_shown_movies(
    movies,
    exclude_movie_ids=None,
    exclude_movie_titles=None,
):
    """Remove previously shown movies by ID or normalized title."""

    excluded_ids = {
        str(value)
        for value in (exclude_movie_ids or [])
        if value is not None
    }

    excluded_titles = {
        normalize_movie_title(value)
        for value in (exclude_movie_titles or [])
        if isinstance(value, str) and value.strip()
    }

    return [
        movie
        for movie in movies
        if str(get_movie_value(movie, "id")) not in excluded_ids
        and normalize_movie_title(
            get_movie_value(movie, "title")
        ) not in excluded_titles
    ]


def get_movie_identity(movie):
    """
    Build a duplicate-detection key.

    Same normalized title, year and language are treated
    as the same movie even if their database IDs differ.
    """

    title = normalize_movie_title(
        get_movie_value(movie, "title")
    )

    if not title:
        return None

    year = get_movie_value(movie, "release_year")

    language = (
        get_movie_value(movie, "language")
        or get_movie_value(movie, "original_language")
    )

    if isinstance(language, str):
        normalized_codes = normalize_language(language)

        language = (
            normalized_codes[0]
            if normalized_codes
            else language.lower()
        )

    return (
        title,
        year,
        language,
    )


class MergedMovie:
    """Expose merged metadata without modifying the original ORM object."""

    def __init__(self, original, overrides):
        self._original = original
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._original, name)


MERGE_LIST_FIELDS = {
    "genres",
    "keywords",
    "primary_emotions",
    "secondary_emotions",
    "emotional_experiences",
    "mood_tags",
    "themes",
    "streaming_providers",
}

MERGE_TEXT_FIELDS = {"overview", "storyline", "tagline"}

MERGE_FILL_FIELDS = {
    "original_title",
    "runtime",
    "content_rating",
    "emotional_intensity",
    "emotional_tone",
    "ending_type",
    "is_happy_ending",
    "poster_path",
    "backdrop_path",
    "streaming_region",
}


def _merge_json_values(first, second):
    """Combine JSON metadata without duplicating values."""

    if first is None:
        return second

    if second is None:
        return first

    if isinstance(first, list) and isinstance(second, list):
        result = list(first)
        for value in second:
            if value not in result:
                result.append(value)
        return result

    if isinstance(first, dict) and isinstance(second, dict):
        result = dict(first)
        for key, value in second.items():
            if key not in result:
                result[key] = value
            elif isinstance(result[key], (list, dict)) and isinstance(
                value, type(result[key])
            ):
                result[key] = _merge_json_values(result[key], value)
        return result

    if isinstance(first, (list, dict)) and not first:
        return second

    return first



def merge_content_safety_metadata(first, second):
    """Merge safety reviews conservatively, preserving review history."""

    if not isinstance(first, dict) and not isinstance(second, dict):
        return None

    first = first if isinstance(first, dict) else {}
    second = second if isinstance(second, dict) else {}

    merged = {}

    categories = {
        category
        for category in set(first) | set(second)
        if isinstance(category, str)
        and not validate_category_metadata(category, {"status": "unknown"})
    }

    for category in sorted(categories):
        entries = []

        for metadata in (first.get(category), second.get(category)):
            if (
                isinstance(metadata, dict)
                and not validate_category_metadata(category, metadata)
            ):
                entries.append(deepcopy(metadata))

        history = []

        for entry in entries:
            for record in entry.get("history", []):
                clean_record = {
                    key: deepcopy(value)
                    for key, value in record.items()
                    if key != "history"
                }
                if clean_record not in history:
                    history.append(clean_record)

        reviews = [
            {
                key: deepcopy(value)
                for key, value in entry.items()
                if key not in {"history"}
            }
            for entry in entries
            if entry.get("status") in {"present", "reviewed_absent"}
        ]

        statuses = {review["status"] for review in reviews}

        if len(statuses) > 1:
            for review in reviews:
                if review not in history:
                    history.append(review)

            result = {"status": "unknown"}

        elif reviews:
            reviews.sort(
                key=lambda review: datetime.fromisoformat(
                    review["reviewed_at"].replace("Z", "+00:00")
                ),
                reverse=True,
            )

            result = reviews[0]

            for older_review in reviews[1:]:
                if older_review not in history:
                    history.append(older_review)

        else:
            result = {"status": "unknown"}

        if history:
            result["history"] = history

        merged[category] = result

    return merged

def merge_movie_metadata(first, second):
    """Merge descriptive metadata while preserving the first record."""

    merged = {}

    for field in MERGE_LIST_FIELDS:
        value = _merge_json_values(
            get_movie_value(first, field),
            get_movie_value(second, field),
        )
        if value is not None:
            merged[field] = value

    for field in MERGE_TEXT_FIELDS:
        values = [
            value
            for value in (
                get_movie_value(first, field),
                get_movie_value(second, field),
            )
            if isinstance(value, str) and value.strip()
        ]
        if values:
            merged[field] = max(values, key=len)

    for field in MERGE_FILL_FIELDS:
        first_value = get_movie_value(first, field)
        second_value = get_movie_value(second, field)

        if first_value is not None and first_value != "":
            merged[field] = first_value
        elif second_value is not None and second_value != "":
            merged[field] = second_value

    safety_metadata = merge_content_safety_metadata(
        get_movie_value(first, "content_safety_metadata"),
        get_movie_value(second, "content_safety_metadata"),
    )

    if safety_metadata is not None:
        merged["content_safety_metadata"] = safety_metadata

    if isinstance(first, dict):
        result = dict(first)
        result.update(merged)
        return result

    return MergedMovie(first, merged)


def deduplicate_movies(movies):
    """Merge duplicate metadata while preserving order and identity."""

    unique_movies = []
    seen_ids = {}
    seen_identities = {}

    for movie in movies:
        movie_id = get_movie_value(movie, "id")
        identity = get_movie_identity(movie)

        existing_index = None

        if movie_id is not None:
            existing_index = seen_ids.get(movie_id)

        if existing_index is None and identity is not None:
            existing_index = seen_identities.get(identity)

        if existing_index is not None:
            merged = merge_movie_metadata(
                unique_movies[existing_index],
                movie,
            )
            unique_movies[existing_index] = merged
            continue

        index = len(unique_movies)
        unique_movies.append(movie)

        if movie_id is not None:
            seen_ids[movie_id] = index

        if identity is not None:
            seen_identities[identity] = index

    removed = len(movies) - len(unique_movies)

    if removed:
        logger.info(
            "Merged metadata from %s duplicate movie records.",
            removed,
        )

    return unique_movies


def merge_movie_candidates(semantic_movies, metadata_movies, limit):
    """
    Interleave semantic and metadata results.

    Merge duplicate metadata while preserving retrieval order.
    """

    combined = []
    max_length = max(len(semantic_movies), len(metadata_movies))

    for index in range(max_length):
        if index < len(semantic_movies):
            combined.append(semantic_movies[index])

        if index < len(metadata_movies):
            combined.append(metadata_movies[index])

    return deduplicate_movies(combined)[:limit]


# --------------------------------------------------
# RETRIEVE MOVIES USING EMBEDDINGS
# --------------------------------------------------

def retrieve_similar_movies(
    query_embedding,
    limit=DEFAULT_RESULT_LIMIT,
    language=None,
    min_year=None,
    max_year=None,
    exclude_movie_ids=None,
    exclude_movie_titles=None,
):
    """
    Retrieve movies using pgvector cosine distance.

    Lower cosine distance means greater similarity.
    """

    if not isinstance(query_embedding, (list, tuple)):
        raise ValueError(
            "Query embedding must be a list or tuple."
        )

    if len(query_embedding) != 384:
        raise ValueError(
            "Query embedding must contain 384 values."
        )

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= MAX_RESULT_LIMIT
    ):
        raise ValueError(
            f"Limit must be between 1 and {MAX_RESULT_LIMIT}."
        )

    db_generator = get_db()
    db = next(db_generator)

    try:
        # Filtered HNSW searches can return zero rows when the initial
        # ANN scan finds too few candidates before applying SQL filters.
        # Iterative scanning continues searching until enough eligible
        # candidates are found or the scan reaches its limits.
        db.execute(
            text("SET LOCAL hnsw.iterative_scan = 'strict_order'")
        )

        query = db.query(Movie).filter(
            Movie.embedding.isnot(None)
        )

        excluded_ids = set()
        for value in exclude_movie_ids or []:
            try:
                excluded_ids.add(int(value))
            except (TypeError, ValueError):
                continue

        if excluded_ids:
            query = query.filter(~Movie.id.in_(excluded_ids))

        # LANGUAGE FILTER
        if language:

            language_codes = normalize_language(language)

            if language_codes:
                query = query.filter(
                    or_(
                        Movie.language.in_(language_codes),
                        Movie.original_language.in_(language_codes),
                    )
                )

        # RELEASE YEAR FILTERS
        if min_year is not None:
            query = query.filter(
                Movie.release_year >= min_year
            )

        if max_year is not None:
            query = query.filter(
                Movie.release_year <= max_year
            )

        # COSINE SIMILARITY
        distance = Movie.embedding.cosine_distance(
            list(query_embedding)
        )

        results = (
            query
            .add_columns(
                distance.label("similarity_distance")
            )
            .order_by(distance.asc())
            .limit(
                min(
                    limit * 2 if exclude_movie_titles else limit,
                    MAX_RESULT_LIMIT,
                )
            )
            .all()
        )

        movies = []

        for movie, similarity_distance in results:

            movie.similarity_distance = float(
                similarity_distance
            )

            movies.append(movie)

        movies = deduplicate_movies(movies)

        movies = exclude_shown_movies(
            movies,
            exclude_movie_ids=exclude_movie_ids,
            exclude_movie_titles=exclude_movie_titles,
        )[:limit]

        logger.info(
            "Retrieved %s similar movies. Language filter: %s",
            len(movies),
            language,
        )

        return movies

    finally:
        db.close()
        db_generator.close()


# --------------------------------------------------
# RETRIEVE MOVIES USING METADATA
# --------------------------------------------------

def retrieve_movies_by_metadata(
    parsed_query=None,
    limit=50,
    language=None,
    min_year=None,
    max_year=None,
    exclude_movie_ids=None,
    exclude_movie_titles=None,
):
    """
    Retrieve movies using structured database metadata.

    Returns SQLAlchemy Movie objects so existing filtering
    and ranking services remain compatible.
    """

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= MAX_RESULT_LIMIT
    ):
        raise ValueError(
            f"Limit must be between 1 and {MAX_RESULT_LIMIT}."
        )

    preferences = (
        parsed_query
        if isinstance(parsed_query, dict)
        else {}
    )

    db_generator = get_db()
    db = next(db_generator)

    try:

        query = db.query(Movie)

        excluded_ids = set()
        for value in exclude_movie_ids or []:
            try:
                excluded_ids.add(int(value))
            except (TypeError, ValueError):
                continue

        if excluded_ids:
            query = query.filter(~Movie.id.in_(excluded_ids))

        # LANGUAGE FILTER
        if language:

            language_codes = normalize_language(language)

            if language_codes:
                query = query.filter(
                    or_(
                        Movie.language.in_(language_codes),
                        Movie.original_language.in_(language_codes),
                    )
                )

        # YEAR FILTERS
        if min_year is not None:
            query = query.filter(
                Movie.release_year >= min_year
            )

        if max_year is not None:
            query = query.filter(
                Movie.release_year <= max_year
            )

        # STRUCTURED METADATA
        metadata_fields = (
            "genres",
            "keywords",
            "themes",
            "streaming_providers",
        )

        filters = {}

        for field in metadata_fields:
            value = preferences.get(field)

            if value:
                filters[field] = value

        # Process candidates in batches so relevant movies are not
        # lost behind an arbitrary top-1000 cutoff.
        from app.services.movie_query_service import apply_list_filters

        batch_size = max(100, min(limit * 10, 500))
        offset = 0
        candidates = []
        results = []

        ordered_query = query.order_by(
            Movie.rating.desc().nullslast(),
            Movie.id.asc(),
        )

        while True:
            batch = (
                ordered_query
                .offset(offset)
                .limit(batch_size)
                .all()
            )

            if not batch:
                break

            # Preserve the original database batch size.
            # Filtering must not affect pagination decisions.
            fetched_batch_size = len(batch)
            offset += fetched_batch_size

            if filters:
                batch = apply_list_filters(batch, filters)

            if batch:
                candidates.extend(batch)
                candidates = deduplicate_movies(candidates)

                results = exclude_shown_movies(
                    candidates,
                    exclude_movie_ids=exclude_movie_ids,
                    exclude_movie_titles=exclude_movie_titles,
                )

                if len(results) >= limit:
                    results = results[:limit]
                    break

            # Stop only when PostgreSQL returned a partial batch.
            if fetched_batch_size < batch_size:
                break

        logger.info(
            "Metadata retrieval completed. Results: %s",
            len(results),
        )

        return results

    finally:
        db.close()
        db_generator.close()


# --------------------------------------------------
# RETRIEVE MOVIES FROM USER QUERY
# --------------------------------------------------

def retrieve_movies_for_query(
    user_query,
    parsed_query=None,
    limit=DEFAULT_RESULT_LIMIT,
    exclude_movie_ids=None,
    exclude_movie_titles=None,
):
    """
    Hybrid retrieval pipeline:

    1. Validate the user query and result limit.
    2. Calculate a bounded candidate pool.
    3. Generate a query embedding.
    4. Retrieve semantic candidates using pgvector.
    5. Retrieve structured metadata candidates.
    6. Interleave and deduplicate candidates.
    7. Apply hybrid ML reranking.
    8. Preserve scores for downstream ranking.

    Returns a larger candidate list for the recommendation
    service to filter and rank.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError(
            "User query cannot be empty."
        )

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= MAX_RESULT_LIMIT
    ):
        raise ValueError(
            f"Limit must be between 1 and {MAX_RESULT_LIMIT}."
        )

    preferences = (
        parsed_query
        if isinstance(parsed_query, dict)
        else {}
    )

    language = preferences.get("language")

    # --------------------------------------------------
    # CANDIDATE POOL
    # --------------------------------------------------

    candidate_limit = get_candidate_limit(limit)

    logger.info(
        "Retrieval candidate limit: %s; requested results: %s",
        candidate_limit,
        limit,
    )

    # --------------------------------------------------
    # YEAR FILTERS
    # --------------------------------------------------

    min_year = None
    max_year = None

    release_year = preferences.get("release_year")

    if (
        isinstance(release_year, int)
        and not isinstance(release_year, bool)
    ):
        min_year = release_year
        max_year = release_year

    if preferences.get("min_year") is not None:
        min_year = preferences["min_year"]

    if preferences.get("max_year") is not None:
        max_year = preferences["max_year"]

    # --------------------------------------------------
    # STEP 1: SEMANTIC RETRIEVAL
    # --------------------------------------------------

    retrieval_started = time.perf_counter()
    semantic_movies = []

    try:

        embedding_started = time.perf_counter()
        query_embedding = generate_query_embedding(
            user_query,
            preferences,
        )

        logger.info(
            "PERF query_embedding_ms=%.2f",
            (time.perf_counter() - embedding_started) * 1000,
        )

        if query_embedding is not None:

            semantic_started = time.perf_counter()
            semantic_movies = retrieve_similar_movies(
                query_embedding=query_embedding,
                limit=candidate_limit,
                language=language,
                min_year=min_year,
                max_year=max_year,
                exclude_movie_ids=exclude_movie_ids,
                exclude_movie_titles=exclude_movie_titles,
            )
            logger.info(
                "PERF semantic_db_ms=%.2f",
                (time.perf_counter() - semantic_started) * 1000,
            )

    except Exception:
        logger.exception(
            "Semantic retrieval failed. "
            "Continuing with metadata retrieval."
        )

    # --------------------------------------------------
    # STEP 2: METADATA RETRIEVAL
    # --------------------------------------------------

    metadata_started = time.perf_counter()
    metadata_movies = []

    try:

        metadata_movies = retrieve_movies_by_metadata(
            parsed_query=preferences,
            limit=candidate_limit,
            language=language,
            min_year=min_year,
            max_year=max_year,
            exclude_movie_ids=exclude_movie_ids,
            exclude_movie_titles=exclude_movie_titles,
        )
        logger.info(
            "PERF metadata_db_ms=%.2f",
            (time.perf_counter() - metadata_started) * 1000,
        )

    except Exception:
        logger.exception(
            "Metadata retrieval failed."
        )

    # --------------------------------------------------
    # STEP 3: INTERLEAVE AND DEDUPLICATE
    # --------------------------------------------------

    merge_started = time.perf_counter()
    combined_movies = merge_movie_candidates(
        semantic_movies=semantic_movies,
        metadata_movies=metadata_movies,
        limit=candidate_limit,
    )

    combined_movies = exclude_shown_movies(
        combined_movies,
        exclude_movie_ids=exclude_movie_ids,
        exclude_movie_titles=exclude_movie_titles,
    )

    logger.info(
        "PERF candidate_merge_ms=%.2f",
        (time.perf_counter() - merge_started) * 1000,
    )

    logger.info(
        "Candidate merging completed: semantic=%s, metadata=%s, unique=%s",
        len(semantic_movies),
        len(metadata_movies),
        len(combined_movies),
    )

    # --------------------------------------------------
    # STEP 4: HYBRID ML RERANKING
    # --------------------------------------------------

    hybrid_movies = combined_movies
    hybrid_started = time.perf_counter()

    if combined_movies:

        try:

            try:
                # Reuse the full-database indexes initialized at startup.
                hybrid_engine = get_hybrid_recommender()

            except RuntimeError:
                # Preserve the existing fallback if startup indexing failed.
                logger.warning(
                    "Shared hybrid index unavailable. "
                    "Using a temporary candidate-pool index."
                )
                hybrid_engine = HybridMovieRecommender()
                hybrid_engine.fit(combined_movies)

            hybrid_exclude_ids = set()

            for value in exclude_movie_ids or []:
                try:
                    hybrid_exclude_ids.add(int(value))
                except (TypeError, ValueError, OverflowError):
                    continue

            # Enrich lexical retrieval with desired emotional tags only.
            # Keep current emotions out of the recommendation query.
            emotion_mapping = preferences.get("emotion_mapping", {})
            recommendation_tags = (
                emotion_mapping.get("recommendation_tags", [])
                if isinstance(emotion_mapping, dict)
                else []
            )

            if not isinstance(recommendation_tags, list):
                recommendation_tags = []

            desired_tags = [
                tag.strip()
                for tag in recommendation_tags
                if isinstance(tag, str) and tag.strip()
            ]

            emotion_direction = str(
                preferences.get("emotion_direction") or ""
            ).strip().upper()

            if emotion_direction == "CHANGE" and desired_tags:
                # Mood-change requests should retrieve by the desired
                # viewing experience, not the user's current negative mood.
                hybrid_query = " ".join(desired_tags)
            else:
                hybrid_query = " ".join(
                    [user_query.strip()] + desired_tags
                )

            logger.info(
                "Hybrid retrieval query: %s",
                hybrid_query,
            )

            hybrid_results = hybrid_engine.recommend(
                query=hybrid_query,
                limit=candidate_limit,
                semantic_results=combined_movies,
                exclude_ids=hybrid_exclude_ids,
                return_all_candidates=True,
            )

            if hybrid_results:

                hybrid_movies = []

                for result in hybrid_results:

                    movie = result["movie"]

                    # Preserve hybrid scores for downstream ranking.
                    movie.hybrid_score = result["hybrid_score"]
                    movie.tfidf_score = result["tfidf_score"]
                    movie.knn_score = result["knn_score"]
                    movie.semantic_score = result["semantic_score"]

                    hybrid_movies.append(movie)

                hybrid_movies = exclude_shown_movies(
                    hybrid_movies,
                    exclude_movie_ids=exclude_movie_ids,
                    exclude_movie_titles=exclude_movie_titles,
                )

            logger.info(
                "Hybrid ML reranking completed. "
                "Candidates: %s, results: %s",
                len(combined_movies),
                len(hybrid_movies),
            )

        except Exception:

            logger.exception(
                "Hybrid ML reranking failed. "
                "Using existing semantic and metadata results."
            )

    # --------------------------------------------------
    # STEP 5: FINAL RETRIEVAL SUMMARY
    # --------------------------------------------------

    logger.info(
        "PERF hybrid_reranking_ms=%.2f",
        (time.perf_counter() - hybrid_started) * 1000,
    )

    logger.info(
        "Hybrid retrieval completed: "
        "semantic=%s, metadata=%s, combined=%s",
        len(semantic_movies),
        len(metadata_movies),
        len(hybrid_movies),
    )

    logger.info(
        "PERF total_retrieval_ms=%.2f",
        (time.perf_counter() - retrieval_started) * 1000,
    )

    return hybrid_movies
