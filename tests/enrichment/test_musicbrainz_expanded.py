from unittest.mock import Mock, patch

from app.services.enrichment.musicbrainz_service import (
    search_soundtrack_recordings_expanded,
)


def _response(recordings):
    response = Mock()
    response.json.return_value = {"recordings": recordings}
    response.raise_for_status.return_value = None
    return response


def _recording(recording_id, title):
    return {
        "id": recording_id,
        "title": title,
        "length": 180000,
        "artist-credit": [{"name": "Test Artist"}],
    }


def test_expanded_search_fetches_multiple_pages_and_deduplicates():
    first_page = [
        _recording("id-1", "Song One"),
        _recording("id-2", "Song Two"),
    ]
    second_page = [
        _recording("id-2", "Song Two"),
        _recording("id-3", "Song Three"),
    ]

    with (
        patch(
            "app.services.enrichment.musicbrainz_service.requests.get",
            side_effect=[
                _response(first_page),
                _response(second_page),
            ],
        ) as mock_get,
        patch("app.services.enrichment.musicbrainz_service.time.sleep"),
    ):
        results = search_soundtrack_recordings_expanded(
            "Test Movie soundtrack",
            limit=4,
            page_size=2,
        )

    assert [item["recording_id"] for item in results] == [
        "id-1", "id-2", "id-3"
    ]
    assert mock_get.call_count == 2
    assert mock_get.call_args_list[0].kwargs["params"]["offset"] == 0
    assert mock_get.call_args_list[1].kwargs["params"]["offset"] == 2


def test_expanded_search_returns_empty_for_blank_query():
    assert search_soundtrack_recordings_expanded("   ") == []


def test_expanded_search_respects_result_limit():
    page = [
        _recording(f"id-{index}", f"Song {index}")
        for index in range(3)
    ]

    with (
        patch(
            "app.services.enrichment.musicbrainz_service.requests.get",
            return_value=_response(page),
        ) as mock_get,
        patch("app.services.enrichment.musicbrainz_service.time.sleep"),
    ):
        results = search_soundtrack_recordings_expanded(
            "Test Movie soundtrack",
            limit=2,
            page_size=3,
        )

    assert len(results) == 2
    assert mock_get.call_count == 1
