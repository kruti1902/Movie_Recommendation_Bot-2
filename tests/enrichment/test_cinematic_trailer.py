from unittest.mock import patch

import pytest

from ui.components.cinematic.cinematic_trailer import (
    _get_video_id,
    display_cinematic_trailer,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.youtube.com/watch?v=abcdefghijk", "abcdefghijk"),
        ("https://youtu.be/abcdefghijk", "abcdefghijk"),
        ("https://www.youtube.com/embed/abcdefghijk", "abcdefghijk"),
        ("https://www.youtube.com/shorts/abcdefghijk", "abcdefghijk"),
        ("https://example.com/video", None),
    ],
)
def test_get_video_id_from_url(url, expected):
    assert _get_video_id({"url": url}) == expected


def test_get_video_id_rejects_invalid_id():
    assert _get_video_id({"video_id": "invalid"}) is None


def test_display_cinematic_trailer_with_candidate():
    enrichment = {
        "youtube": {
            "video_id": "abcdefghijk",
            "title": "Inception Official Trailer",
            "channel": "Warner Bros.",
            "verified_official": False,
        }
    }

    with (
        patch("ui.components.cinematic.cinematic_trailer.st.subheader") as heading,
        patch("ui.components.cinematic.cinematic_trailer.st.caption") as caption,
        patch("ui.components.cinematic.cinematic_trailer.st.video") as video,
        patch("ui.components.cinematic.cinematic_trailer.st.markdown") as markdown,
    ):
        display_cinematic_trailer(enrichment, {"title": "Inception"})

    heading.assert_called_once_with("Movie Trailer")
    video.assert_called_once_with("https://www.youtube.com/watch?v=abcdefghijk")
    markdown.assert_called_once()
    assert any(
        "Official status not verified" in str(call)
        for call in caption.call_args_list
    )


def test_display_cinematic_trailer_when_unavailable():
    with (
        patch("ui.components.cinematic.cinematic_trailer.st.subheader"),
        patch("ui.components.cinematic.cinematic_trailer.st.info") as info,
    ):
        display_cinematic_trailer(enrichment={}, movie={"title": "Inception"})

    info.assert_called_once_with(
        "A trailer is not available for this movie yet."
    )
