"""Cinematic movie detail page for FeelFlix."""

import html

import streamlit as st


def _safe(value):
    """Escape text before inserting it into HTML."""
    if value is None:
        return ""
    return html.escape(str(value))


def _image_url(path, size="w500"):
    """Build an image URL from a stored image path or existing URL."""
    if not isinstance(path, str) or not path.strip():
        return None

    path = path.strip()

    if path.startswith(("https://", "http://")):
        return path

    return f"https://image.tmdb.org/t/p/{size}/{path.lstrip('/')}"


def _display_tags(values):
    """Render each metadata value as a separate readable tag."""
    if isinstance(values, str):
        values = [values]

    if not isinstance(values, (list, tuple)):
        return ""

    tags = []
    for value in values:
        if not value:
            continue

        label = str(value).replace("_", " ").title()
        tags.append(
            f'<span class="feel-detail-tag">{_safe(label)}</span>'
        )

    return "".join(tags)


def _section_heading(label):
    st.markdown(
        f'<div class="feel-detail-section">{_safe(label)}</div>',
        unsafe_allow_html=True,
    )


def display_movie_details(movie):
    """Render a cinematic detail page for one movie."""

    if not isinstance(movie, dict) or not movie.get("title"):
        st.warning("Movie details are not available.")
        return

    title = _safe(movie.get("title"))
    year = _safe(movie.get("release_year"))
    language = _safe(
        movie.get("language") or movie.get("original_language")
    )
    runtime = movie.get("runtime")
    rating = movie.get("rating")
    vote_count = movie.get("vote_count")
    content_rating = _safe(movie.get("content_rating"))
    tagline = _safe(movie.get("tagline"))

    overview = _safe(
        movie.get("overview")
        or movie.get("storyline")
        or "An overview is not available for this movie yet."
    )

    poster_url = _image_url(movie.get("poster_path"), "w500")
    backdrop_url = _image_url(movie.get("backdrop_path"), "w1280")

    genres = _display_tags(movie.get("genres"))
    emotions = _display_tags(movie.get("primary_emotions"))
    experiences = _display_tags(movie.get("emotional_experiences"))

    metadata = [
        value for value in [
            year,
            language.upper() if language else "",
            f"{runtime} min" if runtime else "",
            content_rating,
        ] if value
    ]

    metadata_html = "".join(
        f'<span class="feel-detail-meta-item">{value}</span>'
        for value in metadata
    )

    genre_html = (
        f'<div class="feel-detail-tags">{genres}</div>'
        if genres else ""
    )

    if backdrop_url:
        hero_background = (
            "background-image: linear-gradient("
            "90deg, rgba(8,9,16,.96) 0%, "
            "rgba(8,9,16,.82) 48%, "
            "rgba(8,9,16,.48) 100%), "
            f"url('{html.escape(backdrop_url, quote=True)}');"
        )
    else:
        hero_background = (
            "background: linear-gradient(120deg, "
            "#11121e 0%, #29213c 55%, #101018 100%);"
        )

    if poster_url:
        poster_html = (
            f'<img class="feel-detail-poster" '
            f'src="{html.escape(poster_url, quote=True)}" '
            f'alt="{title} poster">'
        )
    else:
        poster_html = (
            '<div class="feel-detail-poster-placeholder">'
            "POSTER UNAVAILABLE"
            "</div>"
        )

    if rating is not None:
        rating_html = (
            '<div class="feel-detail-rating">'
            '<span class="feel-detail-rating-star">★</span>'
            f'<span class="feel-detail-rating-value">{_safe(rating)}</span>'
            '<span class="feel-detail-rating-outof">/ 10</span>'
            "</div>"
        )
    else:
        rating_html = ""

    tagline_html = (
        f'<div class="feel-detail-tagline">{tagline}</div>'
        if tagline else ""
    )

    st.markdown(
        """
        <style>
        .feel-detail-page {
            color: #f5f3fa;
        }

        .feel-detail-hero {
            position: relative;
            display: flex;
            align-items: center;
            gap: 38px;
            width: 100%;
            min-height: 430px;
            box-sizing: border-box;
            padding: 42px;
            margin: 8px 0 30px;
            overflow: hidden;
            border-radius: 20px;
            border: 1px solid rgba(255,255,255,.10);
            background-size: cover;
            background-position: center 30%;
            box-shadow: 0 18px 55px rgba(0,0,0,.30);
        }

        .feel-detail-poster-wrap {
            flex: 0 0 225px;
            width: 225px;
        }

        .feel-detail-poster {
            display: block;
            width: 225px;
            height: 335px;
            object-fit: cover;
            border-radius: 13px;
            border: 1px solid rgba(255,255,255,.16);
            box-shadow: 0 18px 45px rgba(0,0,0,.55);
        }

        .feel-detail-poster-placeholder {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 225px;
            height: 335px;
            border-radius: 13px;
            background: rgba(255,255,255,.08);
            color: #aaa6b8;
            font-size: 12px;
            letter-spacing: 2px;
        }

        .feel-detail-content {
            flex: 1;
            min-width: 0;
        }

        .feel-detail-kicker {
            color: #c9a9ff;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 3px;
            text-transform: uppercase;
            margin-bottom: 16px;
        }

        .feel-detail-title {
            color: #fff;
            font-size: clamp(32px, 5vw, 54px);
            font-weight: 850;
            line-height: 1.08;
            margin: 0 0 15px;
            overflow-wrap: anywhere;
        }

        .feel-detail-tagline {
            color: #e0d5f3;
            font-size: 16px;
            font-style: italic;
            margin: 0 0 20px;
        }

        .feel-detail-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 9px;
            margin: 0 0 19px;
        }

        .feel-detail-meta-item {
            color: #eeeaf6;
            background: rgba(255,255,255,.10);
            border: 1px solid rgba(255,255,255,.13);
            border-radius: 7px;
            padding: 7px 11px;
            font-size: 12px;
            font-weight: 600;
        }

        .feel-detail-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
        }

        .feel-detail-tag {
            display: inline-flex;
            align-items: center;
            padding: 7px 13px;
            border-radius: 20px;
            background: rgba(174,139,255,.16);
            border: 1px solid rgba(190,165,255,.30);
            color: #eadfff;
            font-size: 12px;
            line-height: 1.3;
        }

        .feel-detail-rating {
            display: flex;
            align-items: baseline;
            gap: 7px;
            margin-top: 22px;
        }

        .feel-detail-rating-star {
            color: #ffc65c;
            font-size: 22px;
        }

        .feel-detail-rating-value {
            color: white;
            font-size: 24px;
            font-weight: 800;
        }

        .feel-detail-rating-outof {
            color: #aaa6b8;
            font-size: 13px;
        }

        .feel-detail-section {
            color: #c9a9ff;
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 2.5px;
            text-transform: uppercase;
            margin: 30px 0 14px;
        }

        .feel-detail-panel {
            background: rgba(255,255,255,.035);
            border: 1px solid rgba(255,255,255,.09);
            border-radius: 15px;
            padding: 22px 24px;
            margin-bottom: 16px;
        }

        .feel-detail-overview {
            color: #dedce8;
            font-size: 15px;
            line-height: 1.85;
            margin: 0;
        }

        .feel-detail-muted {
            color: #aaa6b8;
            font-size: 13px;
            line-height: 1.7;
            margin: 0;
        }

        .feel-detail-divider {
            border: 0;
            border-top: 1px solid rgba(255,255,255,.09);
            margin: 30px 0;
        }

        @media (max-width: 700px) {
            .feel-detail-hero {
                flex-direction: column;
                align-items: flex-start;
                gap: 25px;
                padding: 24px;
            }

            .feel-detail-poster-wrap {
                flex-basis: auto;
            }

            .feel-detail-poster,
            .feel-detail-poster-placeholder {
                width: 165px;
                height: 245px;
            }

            .feel-detail-title {
                font-size: 34px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    hero_html = f"""
    <div class="feel-detail-page">
        <div class="feel-detail-hero" style="{hero_background}">
            <div class="feel-detail-poster-wrap">
                {poster_html}
            </div>

            <div class="feel-detail-content">
                <div class="feel-detail-kicker">
                    FEELFLIX&nbsp; · &nbsp;MOVIE DETAILS
                </div>

                <div class="feel-detail-title">{title}</div>

                {tagline_html}

                <div class="feel-detail-meta">
                    {metadata_html}
                </div>

                {genre_html}

                {rating_html}
            </div>
        </div>
    </div>
    """

    st.markdown(hero_html, unsafe_allow_html=True)

    _section_heading("The Story")

    st.markdown(
        f"""
        <div class="feel-detail-panel">
            <p class="feel-detail-overview">{overview}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if emotions:
        _section_heading("Emotional Themes")
        st.markdown(
            f'<div class="feel-detail-tags">{emotions}</div>',
            unsafe_allow_html=True,
        )

    if experiences:
        _section_heading("Movie Experience")
        st.markdown(
            f'<div class="feel-detail-tags">{experiences}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="feel-detail-divider">', unsafe_allow_html=True)

    _section_heading("Where to Watch")

    st.markdown(
        """
        <div class="feel-detail-panel">
            <p class="feel-detail-muted">
                Streaming availability for India has not been verified
                for this movie. Platforms and watch links will appear
                here only when verified provider information is available.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
