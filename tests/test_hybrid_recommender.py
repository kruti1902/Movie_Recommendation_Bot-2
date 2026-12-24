
"""
Tests for FeelFlix Hybrid Movie Recommendation Engine.
"""

import math

import pytest

from app.ml import hybrid_recommender as hybrid_module
from app.ml.hybrid_recommender import (
    DEFAULT_WEIGHTS,
    HybridMovieRecommender,
    get_movie_key,
    get_movie_value,
    normalize_score,
)


# --------------------------------------------------
# MOCK OBJECTS
# --------------------------------------------------

class FakeVector:
    nnz = 1


class FakeDenseVector:
    def __init__(self, values):
        self.values = values

    def __bool__(self):
        return any(self.values)


class FakeTfidfIndex:
    def __init__(self, results=None):
        self.results = results or []
        self.movies = []
        self.matrix = "fake-matrix"
        self.query_vector = FakeVector()

    def fit(self, movies):
        self.movies = list(movies)
        return self

    def search(self, query, limit=20):
        return self.results[:limit]

    def transform(self, query):
        return self.query_vector

    def get_movie_count(self):
        return len(self.movies)

    def get_feature_count(self):
        return 10


class FakeKnnIndex:
    def __init__(self, results=None):
        self.results = results or []
        self.movies = []
        self.ready = False

    def fit(self, movies, matrix=None):
        self.movies = list(movies)
        self.ready = True
        return self

    def search(self, query_vector, limit=20):
        return self.results[:limit]

    def is_ready(self):
        return self.ready


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture
def movies():
    return [
        {"id": 1, "title": "Happy Days", "release_year": 2007},
        {"id": 2, "title": "The Lunchbox", "release_year": 2013},
        {
            "id": 3,
            "title": "Zindagi Na Milegi Dobara",
            "release_year": 2011,
        },
    ]


@pytest.fixture
def recommender():
    tfidf = FakeTfidfIndex()
    knn = FakeKnnIndex()

    return HybridMovieRecommender(
        tfidf_index=tfidf,
        knn_index=knn,
    )


# --------------------------------------------------
# DEFAULTS AND WEIGHTS
# --------------------------------------------------

def test_default_weights():
    assert DEFAULT_WEIGHTS == {
        "tfidf": 0.35,
        "knn": 0.25,
        "semantic": 0.40,
    }


def test_initialization_uses_default_weights():
    instance = HybridMovieRecommender()

    assert instance.weights == DEFAULT_WEIGHTS
    assert instance.weights is not DEFAULT_WEIGHTS


def test_initialization_accepts_custom_weights():
    weights = {
        "tfidf": 0.5,
        "knn": 0.3,
        "semantic": 0.2,
    }

    instance = HybridMovieRecommender(weights=weights)

    assert instance.weights == weights


@pytest.mark.parametrize(
    "weights",
    [
        {"tfidf": 1, "knn": 1},
        {"tfidf": -1, "knn": 1, "semantic": 1},
        {"tfidf": 0, "knn": 0, "semantic": 0},
        {"tfidf": True, "knn": 0.5, "semantic": 0.5},
        {"tfidf": float("nan"), "knn": 0.5, "semantic": 0.5},
        {"tfidf": float("inf"), "knn": 0.5, "semantic": 0.5},
        {"tfidf": "0.5", "knn": 0.3, "semantic": 0.2},
        {
            "tfidf": 0.5,
            "knn": 0.3,
            "semantic": 0.2,
            "extra": 1,
        },
    ],
)
def test_initialization_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        HybridMovieRecommender(weights=weights)


def test_initialization_rejects_non_mapping_weights():
    with pytest.raises(ValueError):
        HybridMovieRecommender(weights="invalid")


def test_initialization_rejects_overflowing_weights():
    with pytest.raises(ValueError):
        HybridMovieRecommender(
            weights={
                "tfidf": 1e308,
                "knn": 1e308,
                "semantic": 1e308,
            }
        )


# --------------------------------------------------
# MOVIE HELPERS
# --------------------------------------------------

def test_get_movie_value_supports_dictionary():
    movie = {"title": "Airlift"}

    assert get_movie_value(movie, "title") == "Airlift"


def test_get_movie_value_supports_object():
    class Movie:
        title = "Airlift"

    assert get_movie_value(Movie(), "title") == "Airlift"


def test_get_movie_value_returns_none_for_missing_field():
    assert get_movie_value({}, "title") is None


def test_get_movie_key_prefers_id():
    movie = {"id": 10, "title": "Airlift"}

    assert get_movie_key(movie) == ("id", 10)


def test_get_movie_key_uses_title_and_year_without_id():
    movie = {"title": "Airlift", "release_year": 2016}

    assert get_movie_key(movie) == ("title", "airlift", 2016)


def test_get_movie_key_normalizes_title():
    movie = {"title": "  AIRLIFT  ", "release_year": 2016}

    assert get_movie_key(movie) == ("title", "airlift", 2016)


# --------------------------------------------------
# SCORE NORMALIZATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, 0.0),
        (0.5, 0.5),
        (1, 1.0),
        (-1, 0.0),
        (2, 1.0),
        (None, 0.0),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (float("-inf"), 0.0),
        ("invalid", 0.0),
        (True, 0.0),
        (False, 0.0),
    ],
)
def test_normalize_score(score, expected):
    assert normalize_score(score) == expected


# --------------------------------------------------
# FITTING
# --------------------------------------------------

def test_fit_builds_both_indexes(monkeypatch, movies):

    class FakeBuiltTfidf(FakeTfidfIndex):
        pass

    class FakeBuiltKnn(FakeKnnIndex):
        pass

    monkeypatch.setattr(
        hybrid_module,
        "TfidfMovieIndex",
        FakeBuiltTfidf,
    )

    monkeypatch.setattr(
        hybrid_module,
        "KnnMovieIndex",
        FakeBuiltKnn,
    )

    instance = HybridMovieRecommender()
    result = instance.fit(movies)

    assert result is instance
    assert instance.tfidf_index.movies == movies
    assert instance.knn_index.movies == movies
    assert instance.knn_index.is_ready()


def test_fit_rejects_empty_movies(recommender):
    with pytest.raises(ValueError):
        recommender.fit([])


def test_fit_rejects_none_movies(recommender):
    with pytest.raises(ValueError):
        recommender.fit(None)


def test_fit_preserves_old_indexes_if_new_fit_fails(
    monkeypatch,
    recommender,
    movies,
):
    old_tfidf = recommender.tfidf_index
    old_knn = recommender.knn_index

    class BrokenTfidf:
        def fit(self, movies):
            raise RuntimeError("Simulated fitting failure")

    monkeypatch.setattr(
        hybrid_module,
        "TfidfMovieIndex",
        BrokenTfidf,
    )

    with pytest.raises(RuntimeError):
        recommender.fit(movies)

    assert recommender.tfidf_index is old_tfidf
    assert recommender.knn_index is old_knn


# --------------------------------------------------
# CANDIDATE COLLECTION
# --------------------------------------------------

def test_collect_candidates_combines_sources(recommender, movies):
    recommender.tfidf_index.results = [
        {"movie": movies[0], "tfidf_score": 0.9}
    ]

    recommender.knn_index.results = [
        {"movie": movies[1], "knn_score": 0.8}
    ]

    candidates = recommender._collect_candidates(
        query="happy movies",
        limit=10,
    )

    assert len(candidates) == 2
    assert candidates[0]["movie"]["id"] == 1
    assert candidates[1]["movie"]["id"] == 2
    assert candidates[1]["knn_score"] == 0.8
    assert candidates[0]["tfidf_score"] == 0.9


def test_collect_candidates_deduplicates_movies(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movies[0], "tfidf_score": 0.9}
    ]

    recommender.knn_index.results = [
        {"movie": movies[0], "knn_score": 0.8}
    ]

    candidates = recommender._collect_candidates(
        query="happy",
        limit=10,
    )

    assert len(candidates) == 1
    assert candidates[0]["tfidf_score"] == 0.9
    assert candidates[0]["knn_score"] == 0.8


def test_collect_candidates_ignores_invalid_records(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        None,
        {},
        {"movie": None, "tfidf_score": 0.9},
        {"movie": movies[0], "tfidf_score": 0.9},
    ]

    recommender.knn_index.results = [
        None,
        {},
        {"movie": movies[1], "knn_score": 0.8},
    ]

    candidates = recommender._collect_candidates(
        query="happy",
        limit=10,
    )

    assert len(candidates) == 2
    assert {item["movie"]["id"] for item in candidates} == {1, 2}


def test_collect_candidates_supports_score_fallback(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movies[0], "score": 0.85}
    ]

    candidates = recommender._collect_candidates(
        query="happy",
        limit=10,
    )

    assert candidates[0]["tfidf_score"] == 0.85


def test_collect_candidates_includes_semantic_results(
    recommender,
    movies,
):
    semantic_results = [
        {"movie": movies[2], "semantic_score": 0.95}
    ]

    candidates = recommender._collect_candidates(
        query="adventure",
        limit=10,
        semantic_results=semantic_results,
    )

    assert len(candidates) == 1
    assert candidates[0]["semantic_score"] == 0.95


def test_semantic_similarity_score_is_supported(
    recommender,
    movies,
):
    candidates = recommender._collect_candidates(
        query="movie",
        limit=10,
        semantic_results=[
            {"movie": movies[0], "similarity_score": 0.8}
        ],
    )

    assert candidates[0]["semantic_score"] == 0.8


def test_semantic_distance_is_converted_to_score(
    recommender,
    movies,
):
    candidates = recommender._collect_candidates(
        query="movie",
        limit=10,
        semantic_results=[
            {"movie": movies[0], "distance": 0.2}
        ],
    )

    assert candidates[0]["semantic_score"] == pytest.approx(0.8)


def test_semantic_cosine_distance_is_converted(
    recommender,
    movies,
):
    candidates = recommender._collect_candidates(
        query="movie",
        limit=10,
        semantic_results=[
            {"movie": movies[0], "cosine_distance": 0.2}
        ],
    )

    assert candidates[0]["semantic_score"] == pytest.approx(0.8)


def test_invalid_semantic_distance_is_ignored(
    recommender,
    movies,
):
    candidates = recommender._collect_candidates(
        query="movie",
        limit=10,
        semantic_results=[
            {"movie": movies[0], "distance": float("nan")}
        ],
    )

    assert candidates == []


def test_invalid_semantic_results_type_is_rejected(
    recommender,
):
    with pytest.raises(ValueError):
        recommender._collect_candidates(
            query="movie",
            limit=10,
            semantic_results="invalid",
        )


# --------------------------------------------------
# HYBRID SCORING
# --------------------------------------------------

def test_hybrid_scores_use_available_sources(
    recommender,
    movies,
):
    candidates = [
        {
            "movie": movies[0],
            "tfidf_score": 1.0,
            "knn_score": 0.0,
            "semantic_score": 0.0,
        }
    ]

    result = recommender._calculate_hybrid_scores(candidates)

    assert result[0]["hybrid_score"] == 1.0


def test_hybrid_scores_use_weighted_average(
    recommender,
    movies,
):
    candidates = [
        {
            "movie": movies[0],
            "tfidf_score": 0.8,
            "knn_score": 0.6,
            "semantic_score": 0.0,
        }
    ]

    recommender._calculate_hybrid_scores(candidates)

    expected = (
        (0.8 * 0.35) + (0.6 * 0.25)
    ) / (0.35 + 0.25)

    assert candidates[0]["hybrid_score"] == pytest.approx(
        round(expected, 6)
    )


def test_hybrid_scores_do_not_penalize_missing_sources(
    recommender,
    movies,
):
    candidates = [
        {
            "movie": movies[0],
            "tfidf_score": 0.8,
            "knn_score": 0.0,
            "semantic_score": 0.8,
        },
        {
            "movie": movies[1],
            "tfidf_score": 0.8,
            "knn_score": 0.0,
            "semantic_score": 0.0,
        },
    ]

    recommender._calculate_hybrid_scores(candidates)

    assert candidates[0]["hybrid_score"] == pytest.approx(0.8)
    assert candidates[1]["hybrid_score"] == pytest.approx(0.8)


def test_hybrid_scores_are_normalized(
    recommender,
    movies,
):
    candidates = [
        {
            "movie": movies[0],
            "tfidf_score": 2.0,
            "knn_score": -1.0,
            "semantic_score": 0.5,
        }
    ]

    recommender._calculate_hybrid_scores(candidates)

    assert 0.0 <= candidates[0]["hybrid_score"] <= 1.0


def test_hybrid_score_is_zero_when_no_source_is_available(
    recommender,
    movies,
):
    candidates = [
        {
            "movie": movies[0],
            "tfidf_score": 0.0,
            "knn_score": 0.0,
            "semantic_score": 0.0,
        }
    ]

    recommender._calculate_hybrid_scores(candidates)

    assert candidates[0]["hybrid_score"] == 0.0


def test_zero_weight_source_does_not_affect_score(movies):
    instance = HybridMovieRecommender(
        weights={
            "tfidf": 1.0,
            "knn": 0.0,
            "semantic": 0.0,
        }
    )

    candidates = [
        {
            "movie": movies[0],
            "tfidf_score": 0.8,
            "knn_score": 1.0,
            "semantic_score": 1.0,
        }
    ]

    instance._calculate_hybrid_scores(candidates)

    assert candidates[0]["hybrid_score"] == 0.8


# --------------------------------------------------
# RECOMMENDATIONS
# --------------------------------------------------

def test_recommend_returns_ranked_movies(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movies[0], "tfidf_score": 0.9},
        {"movie": movies[1], "tfidf_score": 0.5},
    ]

    results = recommender.recommend(
        query="feel good movies",
        limit=10,
    )

    assert len(results) == 2
    assert results[0]["movie"]["id"] == 1
    assert results[0]["hybrid_score"] >= results[1]["hybrid_score"]


def test_recommend_returns_expected_fields(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movies[0], "tfidf_score": 0.9}
    ]

    result = recommender.recommend("happy", limit=5)[0]

    expected_fields = {
        "movie",
        "hybrid_score",
        "tfidf_score",
        "knn_score",
        "semantic_score",
    }

    assert expected_fields.issubset(result.keys())


def test_recommend_respects_limit(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movie, "tfidf_score": 0.8}
        for movie in movies
    ]

    results = recommender.recommend("movies", limit=2)

    assert len(results) == 2


def test_recommend_can_return_all_candidates(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movie, "tfidf_score": 0.8}
        for movie in movies
    ]

    limited = recommender.recommend(
        "movies",
        limit=1,
    )

    complete = recommender.recommend(
        "movies",
        limit=1,
        return_all_candidates=True,
    )

    assert len(limited) == 1
    assert len(complete) == len(movies)


def test_recommend_excludes_movie_ids(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movie, "tfidf_score": 0.8}
        for movie in movies
    ]

    results = recommender.recommend(
        "movies",
        limit=10,
        exclude_ids={1, 3},
    )

    returned_ids = {
        item["movie"]["id"]
        for item in results
    }

    assert returned_ids == {2}


def test_recommend_returns_empty_for_blank_query(recommender):
    assert recommender.recommend("   ") == []


def test_recommend_returns_empty_for_non_string_query(recommender):
    assert recommender.recommend(None) == []


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, 1.5, "5", None],
)
def test_recommend_rejects_invalid_limit(
    recommender,
    limit,
):
    with pytest.raises(ValueError):
        recommender.recommend("happy", limit=limit)


def test_recommend_requires_indexes():
    instance = HybridMovieRecommender()

    with pytest.raises(RuntimeError):
        instance.recommend("happy movies")


def test_recommend_uses_semantic_results(
    recommender,
    movies,
):
    results = recommender.recommend(
        "adventure",
        semantic_results=[
            {
                "movie": movies[2],
                "semantic_score": 0.95,
            }
        ],
    )

    assert len(results) == 1
    assert results[0]["movie"]["id"] == 3
    assert results[0]["semantic_score"] == 0.95


def test_recommend_combines_tfidf_and_semantic_sources(
    recommender,
    movies,
):
    recommender.tfidf_index.results = [
        {"movie": movies[0], "tfidf_score": 0.9}
    ]

    recommender.knn_index.results = [
        {"movie": movies[1], "knn_score": 0.8}
    ]

    results = recommender.recommend(
        "happy adventure",
        semantic_results=[
            {
                "movie": movies[2],
                "semantic_score": 0.95,
            }
        ],
    )

    assert len(results) == 3

    returned_ids = {
        item["movie"]["id"]
        for item in results
    }

    assert returned_ids == {1, 2, 3}


# --------------------------------------------------
# INDEX STATISTICS
# --------------------------------------------------

def test_index_statistics_before_fit():
    instance = HybridMovieRecommender()

    stats = instance.get_index_statistics()

    assert stats["is_ready"] is False
    assert stats["movie_count"] == 0
    assert stats["feature_count"] == 0


def test_index_statistics_after_fit(
    recommender,
    movies,
):
    recommender.tfidf_index.movies = movies
    recommender.knn_index.ready = True

    stats = recommender.get_index_statistics()

    assert stats["is_ready"] is True
    assert stats["movie_count"] == 3
    assert stats["feature_count"] == 10
    assert stats["weights"] == DEFAULT_WEIGHTS


# --------------------------------------------------
# BASIC MODULE CHECK
# --------------------------------------------------

def test_math_module_is_available():
    assert math.isfinite(1.0)


def test_reference_similarity_uses_plot_and_ignores_titles():
    movies = [
        {
            "id": 101,
            "title": "Dangal",
            "overview": "A father trains his daughters to become champion wrestlers.",
            "genres": ["Drama", "Sport"],
        },
        {
            "id": 102,
            "title": "The Wrestling Family",
            "overview": "A father trains his daughters to become champion wrestlers.",
            "genres": ["Drama", "Sport"],
        },
        {
            "id": 103,
            "title": "Unrelated Crime Story",
            "overview": "Dangal is mentioned here. A detective investigates a criminal gang.",
            "genres": ["Crime", "Thriller"],
        },
    ]

    tfidf_index = hybrid_module.TfidfMovieIndex().fit(movies)
    instance = HybridMovieRecommender(
        tfidf_index=tfidf_index,
        knn_index=FakeKnnIndex(),
    )

    candidates = [
        {
            "movie": movies[1],
            "tfidf_score": 0.0,
            "knn_score": 0.0,
            "semantic_score": 0.0,
        },
        {
            "movie": movies[2],
            "tfidf_score": 0.0,
            "knn_score": 0.0,
            "semantic_score": 0.0,
        },
    ]

    instance._score_candidates_against_reference(
        candidates,
        reference_movie_id=101,
    )

    relevant_score = candidates[0]["tfidf_score"]
    unrelated_score = candidates[1]["tfidf_score"]

    assert relevant_score > unrelated_score
    assert candidates[0]["knn_score"] == relevant_score
    assert candidates[1]["knn_score"] == unrelated_score
