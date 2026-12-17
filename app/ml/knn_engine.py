
"""
FeelFlix - K-Nearest Neighbours Engine

Finds movies with similar textual features using
TF-IDF vectors and cosine distance.
"""

import logging

import numpy as np
from scipy.sparse import issparse
from sklearn.neighbors import NearestNeighbors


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


def _validate_positive_integer(value, name):
    """Reject booleans and non-positive integers."""

    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")


class KnnMovieIndex:
    """
    K-Nearest Neighbours movie retrieval engine.

    Uses cosine distance to identify similar movies.
    """

    def __init__(self, n_neighbors=20):

        _validate_positive_integer(n_neighbors, "n_neighbors")

        self.n_neighbors = int(n_neighbors)

        self.model = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
        )

        self.movies = []
        self.matrix = None
        self.is_fitted = False

    def fit(self, movies, matrix):
        """Fit the KNN model using movie feature vectors."""

        _validate_matrix(matrix, "Feature matrix")

        if movies is None:
            raise ValueError("Movie list cannot be None.")

        movies = list(movies)

        if not movies:
            raise ValueError("Movie list cannot be empty.")

        if len(movies) != matrix.shape[0]:
            raise ValueError(
                "Movie count and feature matrix size do not match."
            )

        # Fit a temporary model first. Preserve the existing index
        # if validation or fitting fails.
        new_model = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
        )

        new_model.fit(matrix)

        self.model = new_model
        self.movies = movies
        self.matrix = matrix
        self.is_fitted = True

        logger.info(
            "KNN index built successfully for %s movies.",
            len(self.movies),
        )

        return self

    def search(self, query_vector, limit=None):
        """Find nearest movies for a query vector."""

        if not self.is_fitted:
            raise RuntimeError("KNN index has not been fitted.")

        _validate_matrix(query_vector, "Query vector")

        if query_vector.shape[0] != 1:
            raise ValueError(
                "Query vector must contain exactly one row."
            )

        if query_vector.shape[1] != self.matrix.shape[1]:
            raise ValueError(
                "Query and movie vectors have different dimensions."
            )

        if limit is None:
            limit = self.n_neighbors

        _validate_positive_integer(limit, "Limit")

        count = min(int(limit), len(self.movies))

        distances, indices = self.model.kneighbors(
            query_vector,
            n_neighbors=count,
        )

        results = []

        for distance, index in zip(distances[0], indices[0]):
            distance = float(distance)

            similarity_score = max(
                0.0,
                min(1.0, 1.0 - distance),
            )

            results.append({
                "movie": self.movies[index],
                "cosine_distance": distance,
                "knn_score": similarity_score,
            })

        return results

    def get_movie_count(self):
        """Return the number of indexed movies."""

        return len(self.movies)

    def is_ready(self):
        """Check whether the KNN index is ready."""

        return self.is_fitted
