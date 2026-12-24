"""
FeelFlix - Shared Hybrid Index Manager

Builds TF-IDF and KNN indexes once using the complete movie database.
The initialized recommender is reused across chat requests.
"""

import logging
from threading import Lock

from sqlalchemy.orm import defer

from app.db import SessionLocal
from app.models import Movie
from app.ml.hybrid_recommender import HybridMovieRecommender


logger = logging.getLogger(__name__)

_hybrid_recommender = None
_initialization_lock = Lock()


def initialize_hybrid_index(force=False):
    """
    Load all movies and initialize the shared hybrid recommender.

    Returns the initialized recommender.
    """

    global _hybrid_recommender

    if _hybrid_recommender is not None and not force:
        return _hybrid_recommender

    with _initialization_lock:

        if _hybrid_recommender is not None and not force:
            return _hybrid_recommender

        db = SessionLocal()

        try:
            logger.info("Loading movies for hybrid index initialization.")

            movies = db.query(Movie).options(defer(Movie.embedding)).all()

            if not movies:
                raise RuntimeError(
                    "Cannot initialize hybrid index: movie database is empty."
                )

            logger.info(
                "Building TF-IDF and KNN indexes for %s movies.",
                len(movies),
            )

            new_recommender = HybridMovieRecommender()
            new_recommender.fit(movies)

            _hybrid_recommender = new_recommender

            logger.info(
                "Shared hybrid index initialized successfully with %s movies.",
                len(movies),
            )

            return _hybrid_recommender

        except Exception:
            logger.exception("Hybrid index initialization failed.")
            raise

        finally:
            db.close()


def get_hybrid_recommender():
    """Return the shared recommender if it has been initialized."""

    if _hybrid_recommender is None:
        raise RuntimeError(
            "Shared hybrid index is not initialized."
        )

    return _hybrid_recommender


def is_hybrid_index_initialized():
    """Check whether the shared recommender is ready."""

    return _hybrid_recommender is not None


def reset_hybrid_index():
    """Reset the shared index. Primarily useful for tests."""

    global _hybrid_recommender

    with _initialization_lock:
        _hybrid_recommender = None
