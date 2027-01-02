"""Interactive information sections for FeelFlix cinematic pages."""

import streamlit as st

from ui.components.cinematic.streaming import display_streaming_section


def _items(value):
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item]
    return []


def _show_list(label, values):
    values = _items(values)

    if values:
        st.markdown(f"**{label}**")
        for value in values:
            st.write(f"• {value}")
    else:
        st.info(f"{label} information is not available yet.")


def _show_text(value, fallback):
    if value and str(value).strip():
        st.write(value)
    else:
        st.info(fallback)


def display_movie_sections(movie):
    """Render independent cinematic information tabs."""

    tabs = st.tabs([
        "Overview",
        "Story & Plot",
        "Cast & Crew",
        "Actors & Actresses",
        "Director & Producers",
        "Music & Songs",
        "Reviews & Ratings",
        "Streaming Platforms",
    ])

    with tabs[0]:
        st.subheader("Movie Overview")
        _show_text(
            movie.get("overview"),
            "A movie overview is not available.",
        )

        genres = movie.get("genres")
        _show_list("Genres", genres)

        st.divider()
        st.subheader("Official Trailer")

        videos = movie.get("videos") or []
        trailers = [
            video for video in videos
            if isinstance(video, dict)
            and video.get("type") == "Trailer"
            and video.get("url", "").startswith("https://www.youtube.com/")
        ]

        if trailers:
            for trailer in trailers[:2]:
                st.caption(trailer.get("name") or "Official trailer")
                st.video(trailer["url"])
        else:
            st.info("A verified trailer is not available.")

    with tabs[1]:
        st.subheader("Story & Plot")
        _show_text(
            movie.get("storyline") or movie.get("overview"),
            "Detailed plot information is not available.",
        )

        if movie.get("tagline"):
            st.caption(f"“{movie['tagline']}”")

    with tabs[2]:
        st.subheader("Cast & Crew")
        _show_list("Cast", movie.get("cast"))
        st.divider()
        _show_list("Directors", movie.get("director"))

    with tabs[3]:
        st.subheader("Actors & Actresses")
        _show_list("Available cast members", movie.get("cast"))

    with tabs[4]:
        st.subheader("Director & Producers")
        _show_list("Director", movie.get("director"))
        _show_list("Producers", movie.get("producers"))

    with tabs[5]:
        st.subheader("Music & Songs")
        _show_list(
            "Songs and music",
            movie.get("songs") or movie.get("soundtrack"),
        )

    with tabs[6]:
        st.subheader("Reviews & Ratings")

        rating = movie.get("rating")
        vote_count = movie.get("vote_count")

        if rating is not None:
            st.metric("Movie rating", f"{rating}/10")

        if vote_count is not None:
            st.caption(f"Based on {vote_count} votes.")

        _show_text(
            movie.get("reviews"),
            "Individual movie reviews are not available.",
        )

    with tabs[7]:
        display_streaming_section(
            movie.get("cinematic_providers")
        )
