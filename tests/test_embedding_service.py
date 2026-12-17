
import numpy as np
import pytest

from app.services import embedding_service


class FakeEmbeddingModel:
    def __init__(self, dimensions=384):
        self.dimensions = dimensions
        self.received_text = None
        self.normalize = None

    def encode(self, text, normalize_embeddings=True):
        self.received_text = text
        self.normalize = normalize_embeddings

        return np.ones(self.dimensions, dtype=float)


def test_generate_embedding_returns_384_dimensions(monkeypatch):
    model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda: model
    )

    result = embedding_service.generate_embedding("A romantic movie")

    assert len(result) == 384
    assert isinstance(result, list)
    assert model.normalize is True


def test_generate_embedding_rejects_empty_text():
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("")


def test_generate_embedding_rejects_invalid_input():
    with pytest.raises(ValueError):
        embedding_service.generate_embedding(None)


def test_generate_embedding_rejects_wrong_dimensions(monkeypatch):
    model = FakeEmbeddingModel(dimensions=100)

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda: model
    )

    with pytest.raises(ValueError):
        embedding_service.generate_embedding("Test movie")


def test_query_embedding_includes_emotional_preferences(monkeypatch):
    model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda: model
    )

    parsed_query = {
        "current_emotions": ["sadness"],
        "desired_emotions": ["happiness"],
        "desired_experiences": ["feel-good"],
        "language": "Hindi"
    }

    embedding_service.generate_query_embedding(
        "Suggest a movie",
        parsed_query
    )

    assert "Suggest a movie" in model.received_text
    assert "sadness" in model.received_text
    assert "happiness" in model.received_text
    assert "feel-good" in model.received_text


def test_query_embedding_rejects_empty_query():
    with pytest.raises(ValueError):
        embedding_service.generate_query_embedding(" ")


def test_movie_embedding_uses_common_embedding_function(monkeypatch):
    expected = [0.1] * 384

    monkeypatch.setattr(
        embedding_service,
        "generate_embedding",
        lambda text: expected
    )

    result = embedding_service.generate_movie_text_embedding(
        "A movie about friendship"
    )

    assert result is expected


def test_cosine_similarity_identical_vectors():
    vector = [1.0] * 384

    result = embedding_service.calculate_cosine_similarity(
        vector,
        vector
    )

    assert result == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    vector_a = [1.0, 0.0] + [0.0] * 382
    vector_b = [0.0, 1.0] + [0.0] * 382

    result = embedding_service.calculate_cosine_similarity(
        vector_a,
        vector_b
    )

    assert result == pytest.approx(0.0)


def test_cosine_similarity_zero_vector():
    vector_a = [0.0] * 384
    vector_b = [1.0] * 384

    result = embedding_service.calculate_cosine_similarity(
        vector_a,
        vector_b
    )

    assert result == 0.0


def test_cosine_similarity_rejects_wrong_dimensions():
    with pytest.raises(ValueError):
        embedding_service.calculate_cosine_similarity(
            [1.0] * 100,
            [1.0] * 384
        )
