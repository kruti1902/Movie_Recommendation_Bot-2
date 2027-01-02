"""
FeelFlix - Movie Cards

Displays recommended movies in Streamlit card layouts.
"""

import streamlit as st


TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"


def get_poster_url(poster_path):
    """Convert a TMDB poster path into a complete image URL."""

    if not poster_path:
        return None

    poster_path = str(poster_path).strip()

    if not poster_path:
        return None

    if poster_path.startswith(("http://", "https://")):
        return poster_path

    return f"{TMDB_IMAGE_BASE_URL}/{poster_path.lstrip('/')}"


def display_movie_card(movie, index=0):
    """Display one movie card with a detail-page action."""

    if not isinstance(movie, dict):
        return

    with st.container(border=True):

        poster_column, details_column = st.columns([1, 2.5])

        with poster_column:

            poster_url = get_poster_url(movie.get("poster_path"))

            if poster_url:
                try:
                    st.image(poster_url, use_container_width=True)
                except Exception:
                    st.caption("Poster unavailable")
            else:
                st.markdown("🎬")
                st.caption("Poster unavailable")

        with details_column:

            title = movie.get("title") or "Untitled Movie"
            release_year = movie.get("release_year")

            if release_year:
                st.subheader(f"{title} ({release_year})")
            else:
                st.subheader(title)

            rating = movie.get("rating")

            if rating is not None:
                st.caption(f"⭐ Rating: {rating}/10")

            language = movie.get("language")

            if language:
                st.caption(f"🌐 Language: {language}")

            genres = movie.get("genres") or []

            if isinstance(genres, str):
                genres = [genres]

            if genres:
                st.write("**Genres:** " + ", ".join(map(str, genres)))

            overview = movie.get("storyline") or movie.get("overview")

            if overview:
                st.write(overview)

            experiences = movie.get("emotional_experiences") or []

            if isinstance(experiences, str):
                experiences = [experiences]

            if experiences:
                st.write("**Emotional Experience:**")
                st.caption(" • ".join(map(str, experiences)))

            emotions = movie.get("primary_emotions") or []

            if isinstance(emotions, str):
                emotions = [emotions]

            if emotions:
                st.write("**Emotions:** " + ", ".join(map(str, emotions)))

            intensity = movie.get("emotional_intensity")

            if intensity is not None:
                st.caption(f"Emotional intensity: {intensity}/5")

            ending = movie.get("ending_type")

            if ending:
                st.caption(f"🎭 Ending: {ending}")

            score = movie.get("recommendation_score")

            if score is not None:
                st.caption(f"FeelFlix match score: {score}")

            if st.button(
                "View Details",
                key=f"movie_details_{movie.get('id', title)}_{index}",
                use_container_width=True,
            ):
                st.session_state.selected_movie_detail = movie
                st.rerun()


def display_movie_cards(recommendations):
    """Display multiple recommended movies."""

    if not recommendations:
        st.info(
            "I couldn't find matching movies right now. "
            "Try describing your mood or preferences differently."
        )
        return

    st.subheader("🎬 Recommended Movies")

    for index, movie in enumerate(recommendations, start=1):

        if not isinstance(movie, dict):
            continue

        st.markdown(f"**Recommendation {index}**")

        display_movie_card(movie, index=index)
