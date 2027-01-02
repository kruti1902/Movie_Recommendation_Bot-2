from ui.components.cinematic_ott.adapter import group_providers, normalise
from ui.components.cinematic_ott.page import build_html


def test_empty_movie():
    html = build_html({})
    assert html.count('type="radio"') == 7
    assert html.count(">Where to watch</h2>") == 1
    assert "Play trailer" not in html and "Untitled" in html


def test_titles_and_escaping():
    for title in ("Up", "A very long title " * 12, "<script>x</script>"):
        assert "<script>" not in build_html({"title": title})


def test_omdb_shape():
    movie = normalise({
        "Title": "T",
        "Genre": "Drama, Romance",
        "Actors": "A B, C D",
        "Poster": "N/A",
    })
    assert movie["genres"] == ["Drama", "Romance"]
    assert len(movie["cast"]) == 2
    assert movie["poster"] is None


def test_unsafe_urls_and_trailer_verification():
    unsafe_html = build_html({
        "trailer_url": "javascript:alert(1)",
        "trailer_verified": True,
    })
    assert "javascript:" not in unsafe_html
    assert "<iframe" not in unsafe_html

    unverified_html = build_html({
        "trailer_url": "https://example.com/v",
        "trailer_verified": False,
    })
    assert "<iframe" not in unverified_html

    verified_external_html = build_html({
        "trailer_url": "https://example.com/v",
        "trailer_verified": True,
    })
    assert "<iframe" not in verified_external_html

    verified_youtube_html = build_html({
        "trailer_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "trailer_verified": True,
    })
    assert "<iframe" in verified_youtube_html
    assert "youtube-nocookie.com/embed/dQw4w9WgXcQ" in verified_youtube_html


def test_providers():
    groups = group_providers([
        {"name": "X", "type": "sub"},
        {
            "name": "X",
            "type": "sub",
            "web_url": "https://example.com",
        },
    ])
    assert list(groups) == ["Subscription"]
    assert groups["Subscription"][0]["url"] == "https://example.com"
