from unittest.mock import Mock, patch

import pytest

from app.services.enrichment.youtube_service import (
    _is_trailer_result,
    _matches_movie_title,
)


@pytest.mark.parametrize(
    "movie_title,result_title",
    [
        ("Inception", "Inception Official Trailer"),
        ("The Batman", "Batman Official Trailer"),
        ("Dangal", "Dangal Official Trailer"),
        ("3 Idiots", "3 Idiots Official Trailer"),
        ("Yeh Jawaani Hai Deewani", "Yeh Jawaani Hai Deewani Trailer"),
    ],
)
def test_matches_correct_movie(movie_title, result_title):
    assert _matches_movie_title(movie_title, result_title)


@pytest.mark.parametrize(
    "movie_title,result_title",
    [
        ("Inception", "Interstellar Official Trailer"),
        ("Dangal", "Dangal 2 Official Trailer"),
        ("Avatar", "Avatar The Way of Water Official Trailer"),
        ("3 Idiots", "3 Idiots Full Movie"),
    ],
)
def test_rejects_unrelated_movie(movie_title, result_title):
    if "Full Movie" in result_title:
        assert not _is_trailer_result(result_title)
    else:
        assert not _matches_movie_title(movie_title, result_title)


@pytest.mark.parametrize(
    "result_title",
    [
        "3 Idiots Full Movie",
        "Dangal Full Songs Jukebox",
        "Inception Movie Scene",
        "Inception Interview",
        "Inception Movie Review",
    ],
)
def test_rejects_non_trailer_content(result_title):
    assert not _is_trailer_result(result_title)


@pytest.mark.parametrize(
    "result_title",
    [
        "Inception Official Trailer",
        "Dangal Official Teaser",
        "3 Idiots Trailer",
    ],
)
def test_accepts_trailer_content(result_title):
    assert _is_trailer_result(result_title)


from app.services.enrichment.youtube_service import _matches_movie_year


@pytest.mark.parametrize(
    "movie_year,result_title,expected",
    [
        (2009, "Avatar (2009) Official Trailer", True),
        (2009, "Avatar 2022 Official Trailer", False),
        (2009, "Avatar Official Trailer", True),
        (2010, "Inception Official Trailer", True),
    ],
)
def test_matches_movie_year(movie_year, result_title, expected):
    assert _matches_movie_year(movie_year, result_title) is expected



from app.services.enrichment.youtube_service import (
    _build_trailer_search_queries,
)


def test_build_trailer_search_queries():
    assert _build_trailer_search_queries("Inception", 2010) == [
        "Inception 2010 official trailer",
        "Inception 2010 movie trailer",
        "Inception trailer",
    ]


def test_build_trailer_search_queries_without_year():
    assert _build_trailer_search_queries("Dangal") == [
        "Dangal official trailer",
        "Dangal movie trailer",
        "Dangal trailer",
    ]


def test_build_trailer_search_queries_empty_title():
    assert _build_trailer_search_queries("") == []


def test_search_movie_trailer_uses_second_query(monkeypatch):
    from app.services.enrichment.youtube_service import search_movie_trailer

    monkeypatch.setenv("YOUTUBE_API_KEY", "test-api-key")

    first_response = Mock()
    first_response.json.return_value = {"items": []}
    first_response.raise_for_status.return_value = None

    second_response = Mock()
    second_response.json.return_value = {
        "items": [
            {
                "id": {"videoId": "abcdefghijk"},
                "snippet": {
                    "title": "Inception Official Trailer",
                    "channelTitle": "Warner Bros.",
                    "publishedAt": "2010-07-16T00:00:00Z",
                    "thumbnails": {"high": {"url": "https://example.com/thumb.jpg"}},
                },
            }
        ]
    }
    second_response.raise_for_status.return_value = None

    with patch(
        "app.services.enrichment.youtube_service.requests.get",
        side_effect=[first_response, second_response],
    ) as mock_get:
        result = search_movie_trailer("Inception", 2010)

    assert result["video_id"] == "abcdefghijk"
    assert mock_get.call_count == 2
    assert mock_get.call_args_list[0].kwargs["params"]["q"] == (
        "Inception 2010 official trailer"
    )
    assert mock_get.call_args_list[1].kwargs["params"]["q"] == (
        "Inception 2010 movie trailer"
    )


def test_search_movie_trailer_rejects_sequel_before_third_query(monkeypatch):
    from app.services.enrichment.youtube_service import search_movie_trailer

    monkeypatch.setenv("YOUTUBE_API_KEY", "test-api-key")

    sequel_response = Mock()
    sequel_response.json.return_value = {
        "items": [
            {
                "id": {"videoId": "sequelvideo1"},
                "snippet": {"title": "Avatar The Way of Water Official Trailer"},
            }
        ]
    }
    sequel_response.raise_for_status.return_value = None

    empty_response_1 = Mock()
    empty_response_1.json.return_value = {"items": []}
    empty_response_1.raise_for_status.return_value = None

    valid_response = Mock()
    valid_response.json.return_value = {
        "items": [
            {
                "id": {"videoId": "avatarvideo1"},
                "snippet": {"title": "Avatar Official Trailer"},
            }
        ]
    }
    valid_response.raise_for_status.return_value = None

    with patch(
        "app.services.enrichment.youtube_service.requests.get",
        side_effect=[sequel_response, empty_response_1, valid_response],
    ) as mock_get:
        result = search_movie_trailer("Avatar", 2009)

    assert result["video_id"] == "avatarvideo1"
    assert mock_get.call_count == 3
    assert mock_get.call_args_list[2].kwargs["params"]["q"] == "Avatar trailer"
