"""Cast, actors, directors and producers for FeelFlix."""

import streamlit as st


def _value(data, *keys):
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


def _names(value):
    """Normalize names from strings, lists or credit dictionaries."""
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return []

    result = []

    for item in items:
        if isinstance(item, dict):
            name = item.get("name") or item.get("original_name")
            if not name:
                continue

            character = item.get("character")
            if character:
                name = f"{name} as {character}"
        else:
            name = str(item).strip()

        if name and name not in result:
            result.append(name)

    return result


def _credits(movie, enrichment):
    """Collect available credits without requiring TMDB."""
    omdb = enrichment.get("omdb") or {}

    cast = (
        _names(_value(movie, "cast", "actors"))
        or _names(_value(omdb, "actors"))
    )

    director = (
        _names(_value(movie, "director", "directors"))
        or _names(_value(omdb, "director"))
    )

    producers = _names(
        _value(movie, "producers", "producer")
    )

    tmdb = enrichment.get("tmdb") or {}
    tmdb = tmdb if isinstance(tmdb, dict) else {}

    tmdb_cast = _names(tmdb.get("cast"))
    tmdb_directors = _names(tmdb.get("directors"))
    tmdb_producers = _names(tmdb.get("producers"))

    if tmdb_cast:
        cast = tmdb_cast

    if tmdb_directors:
        director = tmdb_directors

    if tmdb_producers:
        producers = tmdb_producers

    return cast, director, producers


def _show_people(label, people):
    st.markdown(f"**{label}**")

    if not people:
        st.info(f"{label} information is not available yet.")
        return

    for person in people:
        st.write(f"• {person}")


def display_cast_crew_section(movie, enrichment=None):
    """Display a compact cast and crew summary."""
    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    cast, directors, producers = _credits(movie, enrichment)

    st.subheader("Cast & Crew")

    _show_people("Main Cast", cast)
    _show_people("Director", directors)
    _show_people("Producers", producers)


def display_actors_section(movie, enrichment=None):
    """Display actor names separately from crew details."""
    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    cast, _, _ = _credits(movie, enrichment)

    st.subheader("Actors & Actresses")

    if not cast:
        st.info("Actor information is not available yet.")
        return

    columns = st.columns(2)

    for index, actor in enumerate(cast):
        with columns[index % 2]:
            st.markdown(f"**{actor}**")


def display_directors_section(movie, enrichment=None):
    """Display director and producer information."""
    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    _, directors, producers = _credits(movie, enrichment)

    st.subheader("Director & Producers")

    _show_people("Director", directors)
    _show_people("Producers", producers)


def display_movie_people(movie, enrichment=None):
    """Display all three people-related sections."""
    tabs = st.tabs([
        "Cast & Crew",
        "Actors & Actresses",
        "Director & Producers",
    ])

    with tabs[0]:
        display_cast_crew_section(movie, enrichment)

    with tabs[1]:
        display_actors_section(movie, enrichment)

    with tabs[2]:
        display_directors_section(movie, enrichment)
