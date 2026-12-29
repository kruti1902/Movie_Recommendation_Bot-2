import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        main,
        "initialize_hybrid_index",
        lambda: None,
    )

    with TestClient(main.app) as test_client:
        yield test_client


def test_recommend_endpoint_returns_database_recommendations(
    client,
    monkeypatch,
):
    captured = {}

    def fake_parse_user_query(user_message):
        captured["query"] = user_message
        return {"language": "English"}

    def fake_get_recommendations(**kwargs):
        captured["recommendation_args"] = kwargs

        return {
            "success": True,
            "message": "Recommendations generated.",
            "recommendations": [
                {"id": 1, "title": "Dangal", "language": "Hindi"}
            ],
            "filters_applied": kwargs["parsed_query"],
        }

    monkeypatch.setattr(main, "parse_user_query", fake_parse_user_query)
    monkeypatch.setattr(main, "get_recommendations", fake_get_recommendations)

    response = client.post(
        "/recommend",
        json={"query": "Suggest Hindi movies", "limit": 5},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["total_recommendations"] == 1
    assert response.json()["recommendations"][0]["title"] == "Dangal"
    assert captured["query"] == "Suggest Hindi movies"
    assert captured["recommendation_args"]["limit"] == 5


def test_explicit_filters_override_extracted_preferences(
    client,
    monkeypatch,
):
    captured = {}

    monkeypatch.setattr(
        main,
        "parse_user_query",
        lambda user_message: {"language": "English"},
    )

    def fake_get_recommendations(**kwargs):
        captured.update(kwargs)
        return {
            "success": True,
            "recommendations": [],
            "filters_applied": kwargs["parsed_query"],
        }

    monkeypatch.setattr(main, "get_recommendations", fake_get_recommendations)

    response = client.post(
        "/recommend",
        json={
            "query": "Suggest Hindi movies",
            "filters": {"language": "Hindi"},
        },
    )

    assert response.status_code == 200
    assert captured["parsed_query"]["language"] == "Hindi"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "Suggest a movie", "limit": 0},
        {"query": "Suggest a movie", "limit": 101},
    ],
)
def test_recommend_endpoint_rejects_invalid_requests(client, payload):
    response = client.post("/recommend", json=payload)

    assert response.status_code == 422


def test_recommend_endpoint_handles_recommendation_service_failure(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "parse_user_query",
        lambda user_message: {},
    )

    def failing_recommendation_service(**kwargs):
        raise RuntimeError("Test service failure")

    monkeypatch.setattr(
        main,
        "get_recommendations",
        failing_recommendation_service,
    )

    response = client.post(
        "/recommend",
        json={"query": "Suggest a movie"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Unable to generate recommendations."


def test_serializer_skips_invalid_movie_records():
    result = main.serialize_recommendations(
        [
            {"id": 1, "title": "Dangal"},
            "invalid record",
            None,
            {"id": 2, "title": "Airlift"},
        ]
    )

    assert result == [
        {"id": 1, "title": "Dangal"},
        {"id": 2, "title": "Airlift"},
    ]
