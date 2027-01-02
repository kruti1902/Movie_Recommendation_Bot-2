"""Cinematic hero section for FeelFlix movie detail pages."""

import os
from datetime import date, datetime
from urllib.parse import urlparse

import streamlit as st


def _first_value(data, *keys):
    """Return the first available, non-empty value."""
    if not isinstance(data, dict):
        return None

    for key in keys:
        value = data.get(key)

        if value is None:
            continue

        if isinstance(value, str):
            value = value.strip()
            if not value or value.upper() == "N/A":
                continue

        return value

    return None


def _format_year(value):
    """Extract a readable release year."""
    if not value:
        return None

    if isinstance(value, (datetime, date)):
        return str(value.year)

    value = str(value).strip()

    if len(value) >= 4 and value[:4].isdigit():
        return value[:4]

    return value


def _format_rating(value):
    """Format a rating without inventing a rating scale."""
    if value is None:
        return None

    try:
        rating = float(str(value).strip())

        if not 0 <= rating <= 10:
            return str(value)

        return f"{rating:.1f}/10"

    except (TypeError, ValueError):
        return str(value)


def _format_runtime(value):
    """Normalize runtime when it is supplied in minutes."""
    if value is None:
        return None

    if isinstance(value, (int, float)):
        minutes = int(value)

        if minutes <= 0:
            return None

        hours, remaining = divmod(minutes, 60)

        if hours:
            return f"{hours}h {remaining}m"

        return f"{remaining} min"

    value = str(value).strip()

    if not value or value.upper() == "N/A":
        return None

    return value


def _format_genres(value):
    """Convert supported genre formats into readable text."""
    if isinstance(value, str):
        genres = [item.strip() for item in value.split(",")]
    elif isinstance(value, (list, tuple, set)):
        genres = []

        for item in value:
            if isinstance(item, dict):
                name = item.get("name")
                if name:
                    genres.append(str(name))
            elif item:
                genres.append(str(item))
    else:
        return None

    genres = list(dict.fromkeys(
        genre for genre in genres if genre.strip()
    ))

    return " · ".join(genres) if genres else None


def _valid_image_source(source):
    """Accept a URL or an existing local image file."""
    if not source:
        return None

    source = str(source).strip()

    if not source or source.upper() == "N/A":
        return None

    parsed = urlparse(source)

    if parsed.scheme in ("http", "https") and parsed.netloc:
        return source

    if os.path.isfile(source):
        return source

    return None


def _show_movie_image(source, caption):
    """Display an image safely, with a graceful fallback."""
    image_source = _valid_image_source(source)

    if image_source:
        try:
            st.image(image_source, use_container_width=True)
            return
        except Exception:
            pass

    st.markdown(
        f"""
        <div style="
            min-height: 190px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 12px;
            background: rgba(128, 128, 128, 0.12);
            padding: 18px;
            text-align: center;
        ">
            <span>{caption}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_cinematic_hero(movie, enrichment=None):
    """
    Render the cinematic hero for an already-selected FeelFlix movie.

    This function:
    - Does not modify the original movie dictionary.
    - Does not select or recommend movies.
    - Does not call external APIs.
    - Uses optional OMDb data only as a supplementary fallback.
    """

    if not isinstance(movie, dict):
        st.warning("Movie information is unavailable.")
        return

    enrichment = enrichment if isinstance(enrichment, dict) else {}
    omdb = enrichment.get("omdb")

    if not isinstance(omdb, dict):
        omdb = {}

    # Original FeelFlix movie data takes priority.
    title = (
        _first_value(movie, "title", "name")
        or _first_value(omdb, "title")
        or "Untitled Movie"
    )

    year = _format_year(
        _first_value(
            movie,
            "release_year",
            "year",
            "release_date",
        )
        or _first_value(omdb, "year")
    )

    rating = _format_rating(
        _first_value(
            movie,
            "vote_average",
            "rating",
            "imdb_rating",
        )
        or _first_value(omdb, "imdb_rating")
    )

    runtime = _format_runtime(
        _first_value(movie, "runtime", "duration")
        or _first_value(omdb, "runtime")
    )

    language = _first_value(
        movie,
        "original_language",
        "language",
    )

    tagline = (
        _first_value(movie, "tagline")
        or None
    )

    overview = (
        _first_value(movie, "overview", "description", "plot")
        or _first_value(omdb, "plot")
    )

    genres = _format_genres(
        _first_value(movie, "genres", "genre")
        or _first_value(omdb, "genre")
    )

    poster = _first_value(
        movie,
        "poster_url",
        "poster",
        "poster_path",
        "image_url",
    )

    backdrop = _first_value(
        movie,
        "backdrop_url",
        "backdrop",
        "backdrop_path",
        "background_image",
    )

    st.markdown(
        """
        <style>
        .feel-flix-hero-caption {
            opacity: 0.78;
            font-size: 0.88rem;
        }
        .feel-flix-hero-tagline {
            font-size: 1.05rem;
            font-style: italic;
            opacity: 0.9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Backdrop
    if backdrop:
        image_source = _valid_image_source(backdrop)

        if image_source:
            try:
                st.image(image_source, use_container_width=True)
            except Exception:
                pass

    # Main hero content
    with st.container():
        poster_col, details_col = st.columns(
            [1, 2.8],
            gap="large",
            vertical_alignment="top",
        )

        with poster_col:
            _show_movie_image(
                poster,
                "Movie poster unavailable",
            )

        with details_col:
            st.title(str(title))

            metadata = []

            if year:
                metadata.append(year)

            if runtime:
                metadata.append(runtime)

            if rating:
                metadata.append(f"★ {rating}")

            if language:
                metadata.append(str(language).upper())

            if metadata:
                st.caption("  •  ".join(metadata))

            if genres:
                st.caption(genres)

            if tagline:
                st.markdown(
                    f'<div class="feel-flix-hero-tagline">'
                    f'{tagline}</div>',
                    unsafe_allow_html=True,
                )

            st.write("")

            if overview:
                st.write(overview)
            else:
                st.caption(
                    "An overview for this movie is not available yet."
                )
