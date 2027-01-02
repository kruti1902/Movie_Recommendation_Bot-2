"""Trailer display component for FeelFlix cinematic movie pages."""

import re
from urllib.parse import urlparse, parse_qs

import streamlit as st


def _get_video_id(trailer):
    """Extract a YouTube video ID from supported URL formats."""

    if not isinstance(trailer, dict):
        return None

    video_id = trailer.get("video_id") or trailer.get("youtube_id")

    if video_id:
        video_id = str(video_id).strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            return video_id

    url = trailer.get("url") or trailer.get("embed_url")

    if not url:
        return None

    try:
        parsed = urlparse(str(url))

        if parsed.hostname in ("youtu.be", "www.youtu.be"):
            candidate = parsed.path.strip("/").split("/")[0]

        elif parsed.hostname in (
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "www.youtube-nocookie.com",
            "youtube-nocookie.com",
        ):
            if parsed.path == "/watch":
                candidate = parse_qs(parsed.query).get("v", [None])[0]
            elif parsed.path.startswith(("/embed/", "/shorts/")):
                candidate = parsed.path.split("/")[2]
            else:
                return None
        else:
            return None

        if candidate and re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
            return candidate

    except (ValueError, IndexError, TypeError):
        return None

    return None


def display_cinematic_trailer(enrichment=None, movie=None):
    """Display an available YouTube trailer without inventing a video."""

    enrichment = enrichment if isinstance(enrichment, dict) else {}
    movie = movie if isinstance(movie, dict) else {}

    youtube = enrichment.get("youtube")

    st.subheader("Movie Trailer")

    if not isinstance(youtube, dict):
        st.info("A trailer is not available for this movie yet.")
        return

    video_id = _get_video_id(youtube)

    if not video_id:
        st.info("A playable YouTube trailer could not be identified.")
        return

    video_url = f"https://www.youtube.com/watch?v={video_id}"

    title = youtube.get("title") or "Movie trailer"
    channel = youtube.get("channel")
    verified = youtube.get("verified_official") is True

    if verified:
        st.caption("Verified official trailer")
    else:
        st.caption(
            "YouTube trailer candidate · Official status not verified"
        )

    try:
        st.video(video_url)
    except Exception:
        st.warning("Embedded playback is unavailable.")

    st.markdown(f"[Open trailer on YouTube]({video_url})")

    st.caption(str(title))

    if channel:
        st.caption(f"Uploaded by: {channel}")


def display_movie_trailer(movie, enrichment=None):
    """Compatibility-friendly entry point for movie trailer display."""
    display_cinematic_trailer(
        enrichment=enrichment,
        movie=movie,
    )
