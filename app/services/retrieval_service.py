
"""
FeelFlix - Retrieval Service

Retrieves semantically similar movies from PostgreSQL
using pgvector cosine distance and combines them with
structured metadata retrieval and hybrid ML reranking.
"""

import logging
import re
import unicodedata

from sqlalchemy import or_

from app.db import get_db
from app.models import Movie
from app.services.embedding_service import generate_query_embedding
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


def deduplicate_movies(movies):
    """Remove duplicate movie records while preserving order."""

    unique_movies = []
    seen_ids = set()
    seen_identities = set()

    for movie in movies:

        movie_id = get_movie_value(movie, "id")
        identity = get_movie_identity(movie)

        if movie_id is not None and movie_id in seen_ids:
            continue

        if identity is not None and identity in seen_identities:
            continue

        if movie_id is not None:
            seen_ids.add(movie_id)

        if identity is not None:
            seen_identities.add(identity)

        unique_movies.append(movie)

    removed = len(movies) - len(unique_movies)

    if removed:
        logger.info(
            "Removed %s duplicate movie records.",
            removed,
        )

    return unique_movies


def merge_movie_candidates(semantic_movies, metadata_movies, limit):
    """
    Interleave semantic and metadata results.

    Preserve source ordering and return at most `limit`
    unique candidates.

    Uses sets for efficient duplicate detection.
    """

    combined_movies = []

    seen_ids = set()
    seen_identities = set()

    max_length = max(
        len(semantic_movies),
        len(metadata_movies),
    )

    for index in range(max_length):

        candidates = []

        if index < len(semantic_movies):
            candidates.append(semantic_movies[index])

        if index < len(metadata_movies):
            candidates.append(metadata_movies[index])

        for movie in candidates:

            movie_id = get_movie_value(movie, "id")
            identity = get_movie_identity(movie)

            duplicate_by_id = (
                movie_id is not None
                and movie_id in seen_ids
            )

            duplicate_by_identity = (
                identity is not None
                and identity in seen_identities
            )

            if duplicate_by_id or duplicate_by_identity:
                continue

            combined_movies.append(movie)

            if movie_id is not None:
                seen_ids.add(movie_id)

            if identity is not None:
                seen_identities.add(identity)

            if len(combined_movies) >= limit:
                return combined_movies

    return combined_movies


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
            "primary_emotions",
            "secondary_emotions",
            "emotional_experiences",
            "mood_tags",
            "themes",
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

            offset += len(batch)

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

            if len(batch) < batch_size:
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

    semantic_movies = []

    try:

        query_embedding = generate_query_embedding(
            user_query,
            preferences,
        )

        if query_embedding is not None:

            semantic_movies = retrieve_similar_movies(
                query_embedding=query_embedding,
                limit=candidate_limit,
                language=language,
                min_year=min_year,
                max_year=max_year,
                exclude_movie_ids=exclude_movie_ids,
                exclude_movie_titles=exclude_movie_titles,
            )

    except Exception:
        logger.exception(
            "Semantic retrieval failed. "
            "Continuing with metadata retrieval."
        )

    # --------------------------------------------------
    # STEP 2: METADATA RETRIEVAL
    # --------------------------------------------------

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

    except Exception:
        logger.exception(
            "Metadata retrieval failed."
        )

    # --------------------------------------------------
    # STEP 3: INTERLEAVE AND DEDUPLICATE
    # --------------------------------------------------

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
        "Candidate merging completed: semantic=%s, metadata=%s, unique=%s",
        len(semantic_movies),
        len(metadata_movies),
        len(combined_movies),
    )

    # --------------------------------------------------
    # STEP 4: HYBRID ML RERANKING
    # --------------------------------------------------

    hybrid_movies = combined_movies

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

            hybrid_results = hybrid_engine.recommend(
                query=user_query,
                limit=candidate_limit,
                semantic_results=combined_movies,
                exclude_ids=hybrid_exclude_ids,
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
        "Hybrid retrieval completed: "
        "semantic=%s, metadata=%s, combined=%s",
        len(semantic_movies),
        len(metadata_movies),
        len(hybrid_movies),
    )

    return hybrid_movies
