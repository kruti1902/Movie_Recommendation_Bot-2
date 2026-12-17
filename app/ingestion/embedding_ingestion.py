
"""
FeelFlix - Embedding Ingestion

Generates 384-dimensional embeddings for movies
and stores them in PostgreSQL using pgvector.
"""

import logging

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.db import get_db
from app.models import Movie


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 32

_model = None


# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

def get_embedding_model():
    """Load the embedding model only once."""

    global _model

    if _model is None:
        model_name = settings.EMBEDDING_MODEL

        logger.info("Loading model: %s", model_name)

        _model = SentenceTransformer(model_name)

        logger.info("Embedding model loaded successfully.")

    return _model


# --------------------------------------------------
# BUILD MOVIE TEXT
# --------------------------------------------------

def build_movie_embedding_text(movie):
    """Combine movie information into searchable text."""

    parts = [
        movie.title,
        movie.original_title,
        movie.overview,
        movie.storyline,
        movie.tagline,
        movie.emotional_tone,
        movie.ending_type,
    ]

    list_fields = [
        movie.genres,
        movie.keywords,
        movie.primary_emotions,
        movie.secondary_emotions,
        movie.emotional_experiences,
        movie.mood_tags,
        movie.themes,
    ]

    for field in list_fields:
        if isinstance(field, list):
            parts.extend(field)
        elif isinstance(field, str):
            parts.append(field)

    return " ".join(
        str(part).strip()
        for part in parts
        if part and str(part).strip()
    )


# --------------------------------------------------
# GENERATE ONE EMBEDDING
# --------------------------------------------------

def generate_movie_embedding(movie, model=None):
    """Generate a normalized 384-dimensional embedding."""

    if model is None:
        model = get_embedding_model()

    text = build_movie_embedding_text(movie)

    if not text:
        raise ValueError(
            f"No text available for movie: {movie.title}"
        )

    embedding = model.encode(
        text,
        normalize_embeddings=True
    )

    embedding = embedding.tolist()

    if len(embedding) != 384:
        raise ValueError(
            f"Expected 384 dimensions, got {len(embedding)}"
        )

    return embedding


# --------------------------------------------------
# PROCESS MOVIES IN BATCHES
# --------------------------------------------------


def process_embedding_ingestion(batch_size=BATCH_SIZE):
    """Generate embeddings for movies without embeddings in safe batches."""

    db_generator = get_db()
    db = next(db_generator)

    processed = 0
    failed = 0
    skipped = 0
    total = db.query(Movie).filter(
        Movie.embedding.is_(None)
    ).count()

    try:
        model = get_embedding_model()

        logger.info(
            "Movies requiring embeddings: %s",
            total
        )

        last_id = 0

        while True:
            movies = (
                db.query(Movie)
                .filter(
                    Movie.embedding.is_(None),
                    Movie.id > last_id
                )
                .order_by(Movie.id)
                .limit(batch_size)
                .all()
            )

            if not movies:
                break

            last_id = movies[-1].id

            valid_movies = []
            valid_texts = []

            for movie in movies:
                text = build_movie_embedding_text(movie)

                if not text:
                    skipped += 1
                    logger.warning(
                        "Skipping empty movie: %s",
                        movie.title
                    )
                    continue

                valid_movies.append(movie)
                valid_texts.append(text)

            if not valid_texts:
                continue

            try:
                embeddings = model.encode(
                    valid_texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False
                )

                for movie, embedding in zip(
                    valid_movies,
                    embeddings
                ):
                    vector = embedding.tolist()

                    if len(vector) != 384:
                        raise ValueError(
                            "Invalid embedding dimension."
                        )

                    movie.embedding = vector

                db.commit()
                processed += len(valid_movies)

            except Exception:
                db.rollback()
                failed += len(valid_movies)

                logger.exception(
                    "Embedding batch failed at movie ID %s",
                    last_id
                )

            if (processed + failed + skipped) % 320 == 0:
                logger.info(
                    "Progress: %s / %s | Success: %s | Failed: %s | Skipped: %s",
                    processed + failed + skipped,
                    total,
                    processed,
                    failed,
                    skipped
                )

        print("\n========== EMBEDDING INGESTION SUMMARY ==========")
        print("Total movies:", total)
        print("Successfully processed:", processed)
        print("Skipped:", skipped)
        print("Failed:", failed)
        print("==================================================")

    finally:
        db.close()
        db_generator.close()



# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    process_embedding_ingestion()
