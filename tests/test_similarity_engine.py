
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from app.ml.similarity_engine import (
    calculate_cosine_similarity,
    calculate_similarity_matrix,
    normalize_similarity,
    rank_by_similarity,
)


# --------------------------------------------------
# COSINE SIMILARITY
# --------------------------------------------------

def test_cosine_similarity_identical_vectors():
    a = np.array([[1.0, 0.0, 1.0]])
    assert calculate_cosine_similarity(a, a) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    assert calculate_cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_none_returns_zero():
    assert calculate_cosine_similarity(None, np.array([[1.0]])) == 0.0


def test_cosine_similarity_dimension_mismatch():
    with pytest.raises(ValueError):
        calculate_cosine_similarity(
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0, 3.0]])
        )


def test_cosine_similarity_rejects_one_dimensional_input():
    with pytest.raises(ValueError):
        calculate_cosine_similarity(
            np.array([1.0, 2.0]),
            np.array([[1.0, 2.0]])
        )


def test_cosine_similarity_rejects_multiple_rows():
    with pytest.raises(ValueError):
        calculate_cosine_similarity(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([[1.0, 2.0]])
        )


# --------------------------------------------------
# SIMILARITY MATRIX
# --------------------------------------------------

def test_similarity_matrix_shape():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = calculate_similarity_matrix(matrix)
    assert result.shape == (2, 2)


def test_similarity_matrix_with_two_matrices():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    result = calculate_similarity_matrix(a, b)
    assert result.shape == (1, 1)
    assert result[0, 0] == pytest.approx(0.0)


def test_similarity_matrix_rejects_none():
    with pytest.raises(ValueError):
        calculate_similarity_matrix(None)


def test_similarity_matrix_rejects_dimension_mismatch():
    with pytest.raises(ValueError):
        calculate_similarity_matrix(
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0, 3.0]])
        )


def test_similarity_matrix_supports_sparse_matrices():
    matrix = csr_matrix([[1.0, 0.0], [0.0, 1.0]])
    result = calculate_similarity_matrix(matrix)
    assert result.shape == (2, 2)


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (-1.0, 0.0),
        (-0.5, 0.25),
        (0.0, 0.5),
        (0.5, 0.75),
        (1.0, 1.0),
        (2.0, 1.0),
        (-2.0, 0.0),
    ],
)
def test_normalize_similarity(score, expected):
    assert normalize_similarity(score) == pytest.approx(expected)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_normalize_rejects_non_finite_scores(score):
    with pytest.raises(ValueError):
        normalize_similarity(score)


@pytest.mark.parametrize("score", ["invalid", None, True, False])
def test_normalize_rejects_non_numeric_scores(score):
    with pytest.raises(ValueError):
        normalize_similarity(score)


# --------------------------------------------------
# MOVIE RANKING
# --------------------------------------------------

def test_rank_by_similarity_orders_movies():
    query = np.array([[1.0, 0.0]])
    matrix = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [0.8, 0.2],
    ])
    movies = ["Movie A", "Movie B", "Movie C"]

    results = rank_by_similarity(query, matrix, movies)

    assert results[0]["movie"] == "Movie B"
    assert results[1]["movie"] == "Movie C"
    assert results[2]["movie"] == "Movie A"


def test_rank_by_similarity_respects_limit():
    query = np.array([[1.0, 0.0]])
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]])
    movies = ["Movie A", "Movie B"]

    results = rank_by_similarity(query, matrix, movies, limit=1)

    assert len(results) == 1


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2", None])
def test_rank_rejects_invalid_limits(limit):
    with pytest.raises(ValueError):
        rank_by_similarity(
            np.array([[1.0, 0.0]]),
            np.array([[1.0, 0.0]]),
            ["Movie A"],
            limit=limit,
        )


def test_rank_rejects_movie_count_mismatch():
    with pytest.raises(ValueError):
        rank_by_similarity(
            np.array([[1.0, 0.0]]),
            np.array([[1.0, 0.0]]),
            ["Movie A", "Movie B"],
        )


def test_rank_rejects_multiple_query_rows():
    with pytest.raises(ValueError):
        rank_by_similarity(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([[1.0, 0.0]]),
            ["Movie A"],
        )


def test_rank_rejects_non_finite_matrix_values():
    with pytest.raises(ValueError):
        rank_by_similarity(
            np.array([[1.0, 0.0]]),
            np.array([[float("nan"), 1.0]]),
            ["Movie A"],
        )
