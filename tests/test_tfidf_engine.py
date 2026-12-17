
import pytest

from app.ml.tfidf_engine import (
    TfidfMovieIndex,
    build_movie_document,
    build_tfidf_index,
)


@pytest.fixture
def sample_movies():
    return [
        {
            "id": 1,
            "title": "The Happy Journey",
            "overview": "A heartwarming story about friendship and happiness.",
            "genres": ["Comedy", "Drama"],
            "primary_emotions": ["happiness"],
            "emotional_experiences": ["feel-good"],
            "ending_type": "happy",
        },
        {
            "id": 2,
            "title": "Broken Hearts",
            "overview": "A heartbreaking romantic story about separation.",
            "genres": ["Romance", "Drama"],
            "primary_emotions": ["sadness"],
            "emotional_experiences": ["heartbreaking"],
            "ending_type": "sad",
        },
        {
            "id": 3,
            "title": "The Last Battle",
            "overview": "An intense action movie about courage and survival.",
            "genres": ["Action", "Thriller"],
            "primary_emotions": ["fear", "excitement"],
            "emotional_experiences": ["intense"],
            "ending_type": "open",
        },
    ]


def test_build_movie_document_includes_important_fields(sample_movies):
    document = build_movie_document(sample_movies[0])

    assert "The Happy Journey" in document
    assert "friendship" in document
    assert "Comedy" in document
    assert "happiness" in document


def test_build_movie_document_supports_nested_metadata():
    movie = {
        "title": "Test Movie",
        "themes": {
            "main": "friendship",
            "secondary": ["family", "hope"],
        },
    }

    document = build_movie_document(movie)

    assert "friendship" in document
    assert "family" in document
    assert "hope" in document


def test_build_movie_document_handles_empty_values():
    movie = {
        "title": None,
        "overview": "",
        "genres": [],
        "keywords": None,
    }

    assert build_movie_document(movie) == ""


def test_tfidf_index_fits_movies(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    assert index.is_fitted is True
    assert index.get_movie_count() == 3
    assert index.get_feature_count() > 0
    assert index.matrix is not None


def test_tfidf_index_rejects_empty_movie_list():
    index = TfidfMovieIndex()

    with pytest.raises(ValueError):
        index.fit([])


def test_tfidf_index_skips_movies_without_searchable_text():
    movies = [
        {"id": 1, "title": "Happy Movie"},
        {"id": 2, "title": None, "overview": ""},
        {"id": 3, "title": "Sad Movie"},
    ]

    index = TfidfMovieIndex().fit(movies)

    assert index.get_movie_count() == 2


def test_search_returns_relevant_movie(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    results = index.search(
        "heartwarming friendship happiness",
        limit=3,
    )

    assert len(results) > 0
    assert results[0]["movie"]["id"] == 1
    assert results[0]["tfidf_score"] > 0


def test_search_returns_results_in_score_order(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    results = index.search(
        "romantic heartbreaking separation",
        limit=3,
    )

    scores = [item["tfidf_score"] for item in results]

    assert scores == sorted(scores, reverse=True)


def test_search_returns_empty_for_unknown_words(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    results = index.search("xyzunknownword123")

    assert results == []


def test_search_handles_empty_query(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    assert index.search("") == []
    assert index.search("   ") == []


def test_search_rejects_invalid_limit(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    with pytest.raises(ValueError):
        index.search("friendship", limit=0)

    with pytest.raises(ValueError):
        index.search("friendship", limit=True)


def test_search_rejects_invalid_min_score(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    with pytest.raises(ValueError):
        index.search("friendship", min_score=-0.1)

    with pytest.raises(ValueError):
        index.search("friendship", min_score=1.1)


def test_search_rejects_unfitted_index():
    index = TfidfMovieIndex()

    with pytest.raises(RuntimeError):
        index.search("romantic movie")


def test_transform_returns_feature_vector(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    vector = index.transform("friendship happiness")

    assert vector.shape[0] == 1
    assert vector.shape[1] == index.get_feature_count()
    assert vector.nnz > 0


def test_transform_rejects_empty_text(sample_movies):
    index = TfidfMovieIndex().fit(sample_movies)

    with pytest.raises(ValueError):
        index.transform("")


def test_build_tfidf_index_convenience_function(sample_movies):
    index = build_tfidf_index(sample_movies)

    assert index.is_fitted is True
    assert index.get_movie_count() == 3
