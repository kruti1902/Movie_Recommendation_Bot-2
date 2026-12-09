
"""
FeelFlix - Retrieval Service

Retrieves semantically similar movies from PostgreSQL
using pgvector cosine distance.
"""

import logging

from sqlalchemy import or_

from app.db import get_db
from app.models import Movie
from app.services.embedding_service import generate_query_embedding


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEFAULT_RESULT_LIMIT = 20
MAX_RESULT_LIMIT = 100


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
    """
    Convert language names into database language codes.

    Example:
        Hindi -> ("hi", "hindi")
        English -> ("en", "english")
        hi -> ("hi", "hindi")
    """

    if not language:
        return None

    if not isinstance(language, str):
        return None

    language = language.strip().lower()

    if not language:
        return None

    for name, codes in LANGUAGE_CODES.items():

        if language == name or language in codes:
            return codes

    # Support other language codes without assuming
    # their full language names.
    return (language,)


# --------------------------------------------------
# RETRIEVE MOVIES USING EMBEDDINGS
# --------------------------------------------------

def retrieve_similar_movies(
    query_embedding,
    limit=DEFAULT_RESULT_LIMIT,
    language=None,
    min_year=None,
    max_year=None,
):
    """
    Retrieve movies using vector similarity.

    Lower cosine distance means greater similarity.
    """

    if not isinstance(query_embedding, (list, tuple)):
        raise ValueError("Query embedding must be a list or tuple.")

    if len(query_embedding) != 384:
        raise ValueError("Query embedding must contain 384 values.")

    if not isinstance(limit, int) or not 1 <= limit <= MAX_RESULT_LIMIT:
        raise ValueError(
            f"Limit must be between 1 and {MAX_RESULT_LIMIT}."
        )

    db_generator = get_db()
    db = next(db_generator)

    try:

        query = db.query(Movie).filter(
            Movie.embedding.isnot(None)
        )

        # ------------------------------------------
        # LANGUAGE FILTER
        # ------------------------------------------

        if language:

            language_codes = normalize_language(language)

            if language_codes:

                query = query.filter(
                    or_(
                        Movie.language.in_(language_codes),
                        Movie.original_language.in_(language_codes),
                    )
                )

        # ------------------------------------------
        # RELEASE YEAR FILTERS
        # ------------------------------------------

        if min_year is not None:
            query = query.filter(
                Movie.release_year >= min_year
            )

        if max_year is not None:
            query = query.filter(
                Movie.release_year <= max_year
            )

        # ------------------------------------------
        # COSINE SIMILARITY
        # ------------------------------------------

        distance = Movie.embedding.cosine_distance(
            list(query_embedding)
        )

        results = (
            query
            .add_columns(
                distance.label("similarity_distance")
            )
            .order_by(distance.asc())
            .limit(limit)
            .all()
        )

        movies = []

        for movie, similarity_distance in results:

            movie.similarity_distance = float(
                similarity_distance
            )

            movies.append(movie)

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
# RETRIEVE MOVIES FROM USER QUERY
# --------------------------------------------------

def retrieve_movies_for_query(
    user_query,
    parsed_query=None,
    limit=DEFAULT_RESULT_LIMIT,
):
    """
    Convert the user's request into an embedding
    and retrieve matching movies.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    query_embedding = generate_query_embedding(
        user_query,
        parsed_query
    )

    language = None
    min_year = None
    max_year = None

    if isinstance(parsed_query, dict):

        language = parsed_query.get("language")

        release_year = parsed_query.get("release_year")

        if isinstance(release_year, int):
            min_year = release_year
            max_year = release_year

    return retrieve_similar_movies(
        query_embedding=query_embedding,
        limit=limit,
        language=language,
        min_year=min_year,
        max_year=max_year,
    )


# --------------------------------------------------
# TEST RETRIEVAL SERVICE
# --------------------------------------------------

if __name__ == "__main__":

    sample_query = (
        "I want a comforting romantic movie "
        "with a happy ending."
    )

    movies = retrieve_movies_for_query(
        sample_query,
        limit=5
    )

    print("\n========== RETRIEVAL SERVICE TEST ==========")

    for movie in movies:
        print(
            f"{movie.title} | "
            f"Year: {movie.release_year} | "
            f"Language: {movie.language} | "
            f"Genres: {movie.genres} | "
            f"Distance: {movie.similarity_distance:.4f}"
        )

    print("Movies retrieved:", len(movies))
    print("============================================")
