from unittest.mock import patch

from ui.components.cinematic import enrichment_display


def test_displays_omdb_details():
    data = {
        "omdb": {
            "plot": "A young wizard begins his journey.",
            "runtime": "152 min",
            "director": "Chris Columbus",
            "imdb_rating": "7.7",
        },
        "youtube": None,
        "musicbrainz": [],
    }

    with patch.object(
        enrichment_display,
        "get_optional_cinematic_enrichment",
        return_value=data,
    ), patch.object(enrichment_display.st, "subheader") as heading, \
         patch.object(enrichment_display.st, "markdown") as markdown:

        enrichment_display.display_optional_cinematic_enrichment(
            {"title": "Harry Potter"}
        )

    heading.assert_any_call("Additional Movie Information")
    assert any("Chris Columbus" in str(call) for call in markdown.call_args_list)


def test_displays_youtube_candidate():
    data = {
        "omdb": None,
        "youtube": {
            "video_id": "test123",
            "embed_url": "https://www.youtube.com/embed/test123",
            "title": "Trailer candidate",
            "channel": "Test Channel",
        },
        "musicbrainz": [],
    }

    with patch.object(
        enrichment_display,
        "get_optional_cinematic_enrichment",
        return_value=data,
    ), patch.object(enrichment_display.st, "video") as video:

        enrichment_display.display_optional_cinematic_enrichment(
            {"title": "Harry Potter"}
        )

    video.assert_called_once_with(
        "https://www.youtube.com/embed/test123"
    )


def test_labels_musicbrainz_as_unverified():
    data = {
        "omdb": None,
        "youtube": None,
        "musicbrainz": [{"title": "Hedwig's Theme", "artists": ["John Williams"]}],
    }

    with patch.object(
        enrichment_display,
        "get_optional_cinematic_enrichment",
        return_value=data,
    ), patch.object(enrichment_display.st, "caption") as caption, \
         patch.object(enrichment_display.st, "write") as write:

        enrichment_display.display_optional_cinematic_enrichment(
            {"title": "Harry Potter"}
        )

    assert any(
        "not verified" in str(call).lower()
        for call in caption.call_args_list
    )
    write.assert_called_once()


def test_handles_empty_enrichment():
    with patch.object(
        enrichment_display,
        "get_optional_cinematic_enrichment",
        return_value={},
    ), patch.object(enrichment_display.st, "subheader") as heading:

        enrichment_display.display_optional_cinematic_enrichment(
            {"title": "Unknown Movie"}
        )

    heading.assert_not_called()
