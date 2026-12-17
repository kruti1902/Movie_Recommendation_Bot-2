
import numpy as np
import pytest

from app.ingestion import embedding_ingestion


class FakeMovie:
    def __init__(self):
        self.title = "Test Movie"
        self.original_title = "Test Movie Original"
        self.overview = "A story about friendship."
        self.storyline = "Friends overcome difficulties."
        self.tagline = "A journey of friendship."
        self.emotional_tone = "Hopeful"
        self.ending_type = "happy"
        self.genres = ["Drama", "Comedy"]
        self.keywords = ["friendship", "family"]
        self.primary_emotions = ["happiness"]
        self.secondary_emotions = ["hope"]
        self.emotional_experiences = ["feel-good"]
        self.mood_tags = ["comfort"]
        self.themes = ["relationships"]


class FakeModel:
    def encode(self, text, normalize_embeddings=True, **kwargs):
        if isinstance(text, list):
            return np.ones((len(text), 384), dtype=float)

        return np.ones(384, dtype=float)


def test_build_movie_embedding_text():
    movie = FakeMovie()

    text = embedding_ingestion.build_movie_embedding_text(movie)

    assert "Test Movie" in text
    assert "friendship" in text
    assert "happy" in text
    assert "Drama" in text


def test_build_movie_embedding_text_includes_emotions():
    movie = FakeMovie()

    text = embedding_ingestion.build_movie_embedding_text(movie)

    assert "happiness" in text
    assert "hope" in text
    assert "feel-good" in text


def test_generate_movie_embedding_returns_384_dimensions():
    movie = FakeMovie()

    result = embedding_ingestion.generate_movie_embedding(
        movie,
        model=FakeModel()
    )

    assert len(result) == 384
    assert isinstance(result, list)


def test_generate_movie_embedding_rejects_empty_text():
    movie = FakeMovie()

    movie.title = None
    movie.original_title = None
    movie.overview = None
    movie.storyline = None
    movie.tagline = None
    movie.emotional_tone = None
    movie.ending_type = None
    movie.genres = []
    movie.keywords = []
    movie.primary_emotions = []
    movie.secondary_emotions = []
    movie.emotional_experiences = []
    movie.mood_tags = []
    movie.themes = []

    with pytest.raises(ValueError):
        embedding_ingestion.generate_movie_embedding(
            movie,
            model=FakeModel()
        )


def test_generate_movie_embedding_rejects_wrong_dimensions():
    class WrongDimensionModel:
        def encode(self, text, normalize_embeddings=True):
            return np.ones(100)

    with pytest.raises(ValueError):
        embedding_ingestion.generate_movie_embedding(
            FakeMovie(),
            model=WrongDimensionModel()
        )


def test_embedding_model_is_cached(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            calls.append(model_name)

    monkeypatch.setattr(
        embedding_ingestion,
        "_model",
        None
    )

    monkeypatch.setattr(
        embedding_ingestion.settings,
        "EMBEDDING_MODEL",
        "test-model",
    )

    monkeypatch.setattr(
        embedding_ingestion,
        "SentenceTransformer",
        FakeSentenceTransformer
    )

    first = embedding_ingestion.get_embedding_model()
    second = embedding_ingestion.get_embedding_model()

    assert first is second
    assert len(calls) == 1
