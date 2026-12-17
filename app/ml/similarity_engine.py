"""
FeelFlix - Cosine Similarity Engine

Calculates similarity between user queries and movies
using TF-IDF or other compatible feature vectors.
"""

import logging
import math

import numpy as np
from scipy.sparse import issparse
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def _validate_matrix(matrix, name):
    """Validate a non-empty, finite, two-dimensional matrix."""

    if matrix is None:
        raise ValueError(f"{name} cannot be None.")

    if not hasattr(matrix, "shape") or len(matrix.shape) != 2:
        raise ValueError(f"{name} must be a 2D matrix.")

    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty.")

    values = matrix.data if issparse(matrix) else np.asarray(matrix)

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values.")

    return matrix


def calculate_cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two single-row vectors."""

    if vector_a is None or vector_b is None:
        return 0.0

    _validate_matrix(vector_a, "vector_a")
    _validate_matrix(vector_b, "vector_b")

    if vector_a.shape[0] != 1 or vector_b.shape[0] != 1:
        raise ValueError("Both inputs must contain exactly one vector.")

    if vector_a.shape[1] != vector_b.shape[1]:
        raise ValueError("Both vectors must have matching dimensions.")

    return float(cosine_similarity(vector_a, vector_b)[0, 0])


def calculate_similarity_matrix(matrix_a, matrix_b=None):
    """Calculate pairwise cosine similarity between two matrices."""

    _validate_matrix(matrix_a, "matrix_a")

    if matrix_b is None:
        matrix_b = matrix_a
    else:
        _validate_matrix(matrix_b, "matrix_b")

    if matrix_a.shape[1] != matrix_b.shape[1]:
        raise ValueError("Both matrices must have matching dimensions.")

    return cosine_similarity(matrix_a, matrix_b)


def normalize_similarity(score):
    """Normalize cosine similarity from [-1, 1] to [0, 1]."""

    if isinstance(score, (bool, np.bool_)) or not isinstance(
        score, (int, float, np.number)
    ):
        raise ValueError("Similarity score must be numeric.")

    score = float(score)

    if not math.isfinite(score):
        raise ValueError("Similarity score must be finite.")

    return max(0.0, min(1.0, (score + 1.0) / 2.0))


def rank_by_similarity(query_vector, movie_matrix, movies, limit=20):
    """Rank movies by cosine similarity to one query vector."""

    _validate_matrix(query_vector, "query_vector")
    _validate_matrix(movie_matrix, "movie_matrix")

    if query_vector.shape[0] != 1:
        raise ValueError("Query vector must contain exactly one row.")

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("Limit must be a positive integer.")

    if movies is None:
        raise ValueError("Movie records are required.")

    if len(movies) != movie_matrix.shape[0]:
        raise ValueError(
            "Movie count and feature matrix size do not match."
        )

    if query_vector.shape[1] != movie_matrix.shape[1]:
        raise ValueError(
            "Query and movie vectors must have matching dimensions."
        )

    scores = cosine_similarity(query_vector, movie_matrix).ravel()
    ranked_indices = np.argsort(scores)[::-1][:limit]

    return [
        {
            "movie": movies[index],
            "similarity_score": float(scores[index]),
        }
        for index in ranked_indices
    ]
