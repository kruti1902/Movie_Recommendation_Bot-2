
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from app.ml.knn_engine import KnnMovieIndex


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

def test_knn_initialization():
    knn = KnnMovieIndex()

    assert knn.n_neighbors == 20
    assert knn.is_ready() is False
    assert knn.get_movie_count() == 0


def test_knn_custom_neighbor_count():
    knn = KnnMovieIndex(n_neighbors=5)

    assert knn.n_neighbors == 5


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "5", None])
def test_knn_rejects_invalid_neighbor_count(value):
    with pytest.raises(ValueError):
        KnnMovieIndex(n_neighbors=value)


# --------------------------------------------------
# FIT
# --------------------------------------------------

def test_fit_successfully_builds_index():
    movies = ["Movie A", "Movie B", "Movie C"]
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.8, 0.2],
    ])

    knn = KnnMovieIndex()
    result = knn.fit(movies, matrix)

    assert result is knn
    assert knn.is_ready() is True
    assert knn.get_movie_count() == 3


def test_fit_supports_sparse_matrix():
    movies = ["Movie A", "Movie B"]
    matrix = csr_matrix([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    knn = KnnMovieIndex()
    knn.fit(movies, matrix)

    assert knn.is_ready() is True
    assert knn.get_movie_count() == 2


def test_fit_rejects_none_matrix():
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit(["Movie A"], None)


def test_fit_rejects_empty_movies():
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit([], np.array([[1.0, 0.0]]))


def test_fit_rejects_none_movies():
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit(None, np.array([[1.0, 0.0]]))


def test_fit_rejects_movie_count_mismatch():
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit(
            ["Movie A", "Movie B"],
            np.array([[1.0, 0.0]])
        )


def test_fit_rejects_one_dimensional_matrix():
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit(
            ["Movie A", "Movie B"],
            np.array([1.0, 0.0])
        )


def test_fit_rejects_empty_matrix():
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit(
            [],
            np.empty((0, 2))
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[float("nan"), 1.0]]),
        np.array([[float("inf"), 1.0]]),
        np.array([[-float("inf"), 1.0]]),
    ],
)
def test_fit_rejects_non_finite_values(matrix):
    knn = KnnMovieIndex()

    with pytest.raises(ValueError):
        knn.fit(["Movie A"], matrix)


# --------------------------------------------------
# SEARCH
# --------------------------------------------------

def create_fitted_knn():
    movies = ["Movie A", "Movie B", "Movie C"]

    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.8, 0.2],
    ])

    return KnnMovieIndex().fit(movies, matrix)


def test_search_returns_results():
    knn = create_fitted_knn()

    query = np.array([[1.0, 0.0]])
    results = knn.search(query)

    assert len(results) == 3
    assert all("movie" in item for item in results)
    assert all("cosine_distance" in item for item in results)
    assert all("knn_score" in item for item in results)


def test_search_returns_most_similar_movie_first():
    knn = create_fitted_knn()

    results = knn.search(np.array([[1.0, 0.0]]))

    assert results[0]["movie"] == "Movie A"


def test_search_respects_limit():
    knn = create_fitted_knn()

    results = knn.search(
        np.array([[1.0, 0.0]]),
        limit=1
    )

    assert len(results) == 1


def test_search_limit_cannot_exceed_movie_count():
    knn = create_fitted_knn()

    results = knn.search(
        np.array([[1.0, 0.0]]),
        limit=100
    )

    assert len(results) == 3


def test_search_before_fit_raises_error():
    knn = KnnMovieIndex()

    with pytest.raises(RuntimeError):
        knn.search(np.array([[1.0, 0.0]]))


def test_search_rejects_none_query():
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.search(None)


def test_search_rejects_one_dimensional_query():
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.search(np.array([1.0, 0.0]))


def test_search_rejects_multiple_query_rows():
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.search(
            np.array([
                [1.0, 0.0],
                [0.0, 1.0],
            ])
        )


def test_search_rejects_dimension_mismatch():
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.search(np.array([[1.0, 0.0, 1.0]]))


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "2"])
def test_search_rejects_invalid_limit(limit):
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.search(
            np.array([[1.0, 0.0]]),
            limit=limit
        )


@pytest.mark.parametrize(
    "query",
    [
        np.array([[float("nan"), 1.0]]),
        np.array([[float("inf"), 1.0]]),
        np.array([[-float("inf"), 1.0]]),
    ],
)
def test_search_rejects_non_finite_query(query):
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.search(query)


# --------------------------------------------------
# INDEX INFORMATION
# --------------------------------------------------

def test_get_movie_count():
    knn = create_fitted_knn()

    assert knn.get_movie_count() == 3


def test_is_ready_after_fit():
    knn = create_fitted_knn()

    assert knn.is_ready() is True


def test_similarity_scores_are_valid():
    knn = create_fitted_knn()

    results = knn.search(np.array([[1.0, 0.0]]))

    for result in results:
        assert 0.0 <= result["knn_score"] <= 1.0


def test_failed_refit_preserves_previous_index():
    knn = create_fitted_knn()

    with pytest.raises(ValueError):
        knn.fit(
            ["Movie A", "Movie B"],
            np.array([[1.0, 0.0]])
        )

    assert knn.is_ready() is True
    assert knn.get_movie_count() == 3
