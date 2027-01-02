"""Overview and story sections for FeelFlix cinematic movie pages."""

import streamlit as st


def _value(data, *keys):
    """Return the first meaningful value."""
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


def _format_genres(value):
    """Normalize movie genres."""
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        items = value
    else:
        return []

    genres = []

    for item in items:
        if isinstance(item, dict):
            item = item.get("name")

        if item:
            genre = str(item).strip()
            if genre and genre not in genres:
                genres.append(genre)

    return genres


def _show_metadata(label, value):
    if value is not None and str(value).strip():
        st.markdown(f"**{label}:** {value}")


def display_overview_section(movie, enrichment=None):
    """Display the movie's unique overview information."""

    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    omdb = enrichment.get("omdb")
    omdb = omdb if isinstance(omdb, dict) else {}

    st.subheader("Overview")

    tagline = _value(movie, "tagline")
    overview = (
        _value(movie, "overview", "description")
        or _value(omdb, "plot")
    )

    if tagline:
        st.markdown(f"*{tagline}*")

    if overview:
        st.write(overview)
    else:
        st.info("A movie overview is not available yet.")

    genres = _format_genres(
        _value(movie, "genres", "genre")
        or _value(omdb, "genre")
    )

    if genres:
        st.markdown("**Genres**")
        st.write(" · ".join(genres))

    with st.expander("Additional movie information"):
        _show_metadata(
            "Release date",
            _value(movie, "release_date", "released")
            or _value(omdb, "released"),
        )
        _show_metadata(
            "Runtime",
            _value(movie, "runtime", "duration")
            or _value(omdb, "runtime"),
        )
        _show_metadata(
            "Language",
            _value(movie, "original_language", "language"),
        )
        _show_metadata(
            "Content rating",
            _value(movie, "content_rating", "rated")
            or _value(omdb, "rated"),
        )
        _show_metadata(
            "Production",
            _value(movie, "production")
            or _value(omdb, "production"),
        )


def display_story_section(movie, enrichment=None):
    """Display detailed story information without duplicating overview."""

    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    omdb = enrichment.get("omdb")
    omdb = omdb if isinstance(omdb, dict) else {}

    st.subheader("Story & Plot")

    story = (
        _value(movie, "storyline", "cinematic_story", "plot")
        or _value(omdb, "plot")
    )

    overview = _value(movie, "overview", "description")

    if story and overview:
        if str(story).strip() == str(overview).strip():
            story = None

    if story:
        st.write(story)
    else:
        st.info(
            "A separate detailed storyline is not available yet."
        )


def display_movie_details(movie, enrichment=None):
    """Display the Overview and Story & Plot sections as tabs."""

    overview_tab, story_tab = st.tabs(
        ["Overview", "Story & Plot"]
    )

    with overview_tab:
        display_overview_section(movie, enrichment)

    with story_tab:
        display_story_section(movie, enrichment)
