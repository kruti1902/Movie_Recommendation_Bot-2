from copy import deepcopy
from unittest.mock import patch

import pytest

from app.services.movie_detail_service import get_cinematic_enrichment


def test_enrichment_returns_all_provider_sections():
    movie = {
        "id": 10,
        "title": "Kabhi Khushi Kabhie Gham",
        "release_year": 2001,
    }

    with (
        patch("app.services.movie_detail_service.get_omdb_movie_details", return_value=None),
        patch("app.services.movie_detail_service.search_movie_trailer", return_value=None),
        patch("app.services.movie_detail_service.search_soundtrack_recordings", return_value=[]),
        patch("app.services.movie_detail_service.get_streaming_sources", return_value=[]),
    ):
        result = get_cinematic_enrichment(
            movie,
            soundtrack_query="Kabhi Khushi Kabhie Gham soundtrack",
        )

    assert set(result["sources"]) == {
        "omdb",
        "youtube",
        "musicbrainz",
        "watchmode",
    }


def test_enrichment_does_not_modify_original_movie():
    movie = {
        "id": 10,
        "title": "Kabhi Khushi Kabhie Gham",
        "release_year": 2001,
    }

    original = deepcopy(movie)

    with (
        patch("app.services.movie_detail_service.get_omdb_movie_details", return_value=None),
        patch("app.services.movie_detail_service.search_movie_trailer", return_value=None),
        patch("app.services.movie_detail_service.search_soundtrack_recordings", return_value=[]),
        patch("app.services.movie_detail_service.get_streaming_sources", return_value=[]),
    ):
        get_cinematic_enrichment(movie)

    assert movie == original


def test_enrichment_rejects_invalid_movie():
    with pytest.raises(TypeError):
        get_cinematic_enrichment(None)


def test_enrichment_requires_movie_title():
    with pytest.raises(ValueError):
        get_cinematic_enrichment({"id": 10})
