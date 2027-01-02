"""Display optional cinematic enrichment without changing existing sections."""

import streamlit as st

from ui.components.cinematic.enrichment import (
    get_optional_cinematic_enrichment,
)


def display_optional_cinematic_enrichment(movie):
    """Render supplementary metadata, trailer candidates and music discoveries."""

    enrichment = get_optional_cinematic_enrichment(movie)

    if not enrichment:
        return

    omdb = enrichment.get("omdb")

    if omdb:
        st.subheader("Additional Movie Information")
        st.caption("Supplementary metadata · OMDb")

        details = [
            ("Plot", omdb.get("plot")),
            ("Released", omdb.get("released")),
            ("Runtime", omdb.get("runtime")),
            ("Genre", omdb.get("genre")),
            ("Director", omdb.get("director")),
            ("Actors", omdb.get("actors")),
            ("Awards", omdb.get("awards")),
            ("IMDb Rating", omdb.get("imdb_rating")),
        ]

        for label, value in details:
            if value and value != "N/A":
                st.markdown(f"**{label}:** {value}")

    youtube = enrichment.get("youtube")

    if youtube and youtube.get("video_id"):
        st.subheader("Trailer")
        st.caption(
            "YouTube trailer candidate · Verify the source before treating it as official."
        )

        video_id = youtube["video_id"]

        video_url = youtube.get("url") or (
            f"https://www.youtube.com/watch?v={video_id}"
        )

        embed_url = youtube.get("embed_url") or (
            f"https://www.youtube.com/embed/{video_id}"
        )

        st.video(embed_url)
        st.markdown(
            f"[Open trailer directly on YouTube]({video_url})"
        )

        st.caption(
            f'{youtube.get("title") or "Trailer candidate"}'
            f' · {youtube.get("channel") or "YouTube"}'
        )

    recordings = enrichment.get("musicbrainz") or []

    if recordings:
        st.subheader("Soundtrack Discoveries")
        st.caption(
            "MusicBrainz recording matches. Film association is not verified."
        )

        for recording in recordings[:10]:
            title = recording.get("title") or "Untitled recording"
            artists = ", ".join(recording.get("artists") or [])
            st.write(
                f"**{title}** — {artists or 'Artist unavailable'}"
            )
