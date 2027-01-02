"""Cast and crew presentation for FeelFlix cinematic pages."""

import streamlit as st

from app.services.enrichment.tmdb_cinematic_service import (
    get_cinematic_credits,
)


def display_cinematic_cast_and_crew(movie):
    """Display detailed cast portraits and selected crew members."""

    if not isinstance(movie, dict):
        return

    tmdb_id = movie.get("tmdb_id")

    if not tmdb_id:
        st.info("Detailed cast and crew information is unavailable.")
        return

    credits = get_cinematic_credits(tmdb_id)

    if not credits:
        st.info("Detailed cast and crew information is unavailable.")
        return

    cast = credits.get("cast", [])
    crew = credits.get("crew", [])

    st.subheader("Cast")

    if cast:
        columns = st.columns(5)

        for index, person in enumerate(cast[:15]):
            with columns[index % 5]:
                if person.get("profile_url"):
                    st.image(
                        person["profile_url"],
                        use_container_width=True,
                    )
                else:
                    st.caption("Portrait unavailable")

                st.markdown(f"**{person['name']}**")

                if person.get("character"):
                    st.caption(person["character"])
    else:
        st.info("Cast information is unavailable.")

    st.divider()
    st.subheader("Crew")

    if crew:
        for person in crew:
            st.markdown(
                f"**{person['job']}** — {person['name']}"
            )
    else:
        st.info("Crew information is unavailable.")
