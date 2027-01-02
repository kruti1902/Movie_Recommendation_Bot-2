from unittest.mock import Mock

import pytest
import requests

from app.services.enrichment import kinocheck_service as service


def _response(payload):
    response = Mock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def test_kinocheck_uses_tmdb_id_and_documented_headers(monkeypatch):
    response = _response({
        "title": "Inception",
        "trailer": {
            "youtube_video_id": "abcdefghijk",
            "title": "Inception Official Trailer",
            "youtube_thumbnail": "https://img.youtube.com/vi/abcdefghijk/maxresdefault.jpg",
        },
    })
    request = Mock(return_value=response)
    monkeypatch.setattr(service.requests, "get", request)
    monkeypatch.setenv("KINO_CHECK_API_KEY", "test-api-key")

    result = service.get_kinocheck_trailer(tmdb_id=27205)

    request.assert_called_once_with(
        service.KINO_CHECK_URL,
        params={"tmdb_id": "27205", "language": "en"},
        headers={
            "X-Api-Key": "test-api-key",
            "X-Api-Host": "api.kinocheck.com",
            "Accept": "application/json",
        },
        timeout=service.REQUEST_TIMEOUT,
    )
    assert result["video_id"] == "abcdefghijk"
    assert result["source"] == "KinoCheck"
    assert result["verified_official"] is True


def test_kinocheck_uses_imdb_id(monkeypatch):
    response = _response({
        "trailer": {"youtube_video_id": "abcdefghijk"}
    })
    request = Mock(return_value=response)
    monkeypatch.setattr(service.requests, "get", request)
    monkeypatch.delenv("KINO_CHECK_API_KEY", raising=False)

    result = service.get_kinocheck_trailer(imdb_id="tt1375666")

    request.assert_called_once_with(
        service.KINO_CHECK_URL,
        params={"imdb_id": "tt1375666", "language": "en"},
        headers={"Accept": "application/json"},
        timeout=service.REQUEST_TIMEOUT,
    )
    assert result["video_id"] == "abcdefghijk"


def test_kinocheck_skips_request_without_id(monkeypatch):
    request = Mock()
    monkeypatch.setattr(service.requests, "get", request)

    assert service.get_kinocheck_trailer() is None
    request.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [None, [], {}, {"trailer": None}, {"trailer": {}}],
)
def test_kinocheck_handles_missing_trailer(monkeypatch, payload):
    monkeypatch.setattr(
        service.requests, "get",
        Mock(return_value=_response(payload)),
    )

    assert service.get_kinocheck_trailer(tmdb_id=27205) is None


def test_kinocheck_handles_request_error(monkeypatch):
    monkeypatch.setattr(
        service.requests, "get",
        Mock(side_effect=requests.exceptions.Timeout("timed out")),
    )

    assert service.get_kinocheck_trailer(tmdb_id=27205) is None


def test_kinocheck_handles_invalid_json(monkeypatch):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.side_effect = ValueError("invalid JSON")
    monkeypatch.setattr(
        service.requests, "get",
        Mock(return_value=response),
    )

    assert service.get_kinocheck_trailer(tmdb_id=27205) is None


def test_kinocheck_uses_trailer_category_from_videos_fallback(monkeypatch):
    response = _response({
        "title": "Avengers: Endgame",
        "trailer": None,
        "videos": [
            {
                "youtube_video_id": "abcdefghijk",
                "title": "Avengers: Endgame Official Trailer",
                "categories": ["Trailer"],
                "thumbnail": "https://example.com/trailer.jpg",
            }
        ],
    })
    monkeypatch.setattr(
        service.requests, "get",
        Mock(return_value=response),
    )

    result = service.get_kinocheck_trailer(tmdb_id=299534)

    assert result["video_id"] == "abcdefghijk"
    assert result["source"] == "KinoCheck"
    assert result["verified_official"] is True


def test_kinocheck_ignores_non_trailer_videos(monkeypatch):
    response = _response({
        "title": "Example Movie",
        "trailer": None,
        "videos": [
            {
                "youtube_video_id": "abcdefghijk",
                "title": "Behind the Scenes",
                "categories": ["Featurette"],
            },
            {
                "youtube_video_id": "lmnopqrstuv",
                "title": "Movie Clip",
                "categories": ["Clip"],
            },
        ],
    })
    monkeypatch.setattr(
        service.requests, "get",
        Mock(return_value=response),
    )

    assert service.get_kinocheck_trailer(tmdb_id=12345) is None


def test_kinocheck_ignores_invalid_video_ids_in_fallback(monkeypatch):
    response = _response({
        "title": "Example Movie",
        "trailer": None,
        "videos": [
            {
                "youtube_video_id": "not-a-valid-youtube-id",
                "title": "Official Trailer",
                "categories": ["Trailer"],
            }
        ],
    })
    monkeypatch.setattr(
        service.requests, "get",
        Mock(return_value=response),
    )

    assert service.get_kinocheck_trailer(tmdb_id=12345) is None
