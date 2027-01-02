"""Premium streaming-platform-style movie detail page for FeelFlix."""

import logging
import os

import streamlit as st

from app.services.enrichment.watchmode_matching import (
    find_watchmode_title,
)
from app.services.enrichment.watchmode_service import (
    get_streaming_sources,
)
from app.services.enrichment.watchmode_adapter import (
    normalize_watchmode_sources,
)

from ui.components.cinematic.movie_data import prepare_movie_data
from ui.components.cinematic.cinematic_layout import (
    display_cinematic_layout,
)

logger = logging.getLogger(__name__)

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/"


def _image_url(path, size="w500"):
    """Convert a relative TMDB image path into a usable URL."""

    if not path:
        return None

    path = str(path).strip()

    if not path:
        return None

    if path.startswith(("https://", "http://")):
        return path

    return f"{TMDB_IMAGE_BASE}{size}/{path.lstrip('/')}"


def display_cinematic_movie_page(movie):
    """Render the complete cinematic experience for one selected movie."""

    try:
        movie = prepare_movie_data(movie, region="IN")
    except Exception:
        logger.exception("Movie data preparation failed.")
        st.error("Movie information could not be loaded.")
        return

    if not isinstance(movie, dict) or not movie:
        st.error("Movie information could not be loaded.")
        return

    # Prepare presentation-only image URLs.
    # Do not modify the original movie database record.
    presentation_movie = dict(movie)

    presentation_movie["poster_url"] = _image_url(
        movie.get("poster_url") or movie.get("poster_path"),
        "w500",
    )

    presentation_movie["backdrop_url"] = _image_url(
        movie.get("backdrop_url") or movie.get("backdrop_path"),
        "w1280",
    )

    # Render the new cinematic layout.
    # Optional enrichment is collected once by cinematic_layout.py.
    display_cinematic_layout(
        presentation_movie,
        streaming_renderer=get_optional_watchmode_data,
    )



def get_optional_watchmode_data(movie):
    """Return normalized Watchmode data without rendering UI."""

    if not isinstance(movie, dict):
        return {}

    if not os.getenv("WATCHMODE_API_KEY"):
        return {}

    title = movie.get("title")
    if not title:
        return {}

    try:
        matched_title = find_watchmode_title(
            title=title,
            year=movie.get("release_year") or movie.get("year"),
            tmdb_id=movie.get("tmdb_id"),
        )

        if not matched_title or not matched_title.get("watchmode_id"):
            return {}

        sources = get_streaming_sources(
            watchmode_id=matched_title["watchmode_id"],
            region="IN",
        )

        provider_data = normalize_watchmode_sources(
            sources,
            region="IN",
        )

        return provider_data if isinstance(provider_data, dict) else {}

    except Exception:
        logger.exception("Watchmode availability lookup failed.")
        return {}

def display_optional_watchmode_availability(movie):
    """Display separately verified Watchmode availability for India."""

    if not isinstance(movie, dict):
        return

    if not os.getenv("WATCHMODE_API_KEY"):
        return

    title = movie.get("title")

    if not title:
        return

    try:
        matched_title = find_watchmode_title(
            title=title,
            year=movie.get("release_year") or movie.get("year"),
            tmdb_id=movie.get("tmdb_id"),
        )

        if (
            not matched_title
            or not matched_title.get("watchmode_id")
        ):
            st.info(
                "Watchmode could not verify this movie's "
                "streaming availability."
            )
            return

        sources = get_streaming_sources(
            watchmode_id=matched_title["watchmode_id"],
            region="IN",
        )

        provider_data = normalize_watchmode_sources(
            sources,
            region="IN",
        )

    except Exception:
        logger.exception("Watchmode availability lookup failed.")
        st.info(
            "Streaming availability is temporarily unavailable."
        )
        return

    st.subheader("Where to Watch")
    st.caption("Streaming availability in India")

    st.caption(
        f"Matched title: {matched_title.get('title')} "
        f"({matched_title.get('year') or 'Year unavailable'})"
    )

    labels = {
        "flatrate": "Subscription",
        "rent": "Rent",
        "buy": "Buy",
        "free": "Free",
        "ads": "Free with Ads",
    }

    providers_data = (
        provider_data.get("providers", {})
        if isinstance(provider_data, dict)
        else {}
    )

    found = False

    for category, label in labels.items():
        providers = providers_data.get(category, [])

        if not providers:
            continue

        found = True
        st.markdown(f"**{label}**")

        for provider in providers:
            name = provider.get(
                "provider_name",
                "Unknown provider",
            )

            url = provider.get("provider_url")

            if (
                isinstance(url, str)
                and url.startswith("https://")
            ):
                st.link_button(
                    f"Open {name}",
                    url,
                )
            else:
                st.write(name)

    if not found:
        st.info(
            "No streaming providers were returned by Watchmode "
            "for this movie in India."
        )

    st.caption(
        "Availability sourced from Watchmode. "
        "Provider catalogues can change. "
        "FeelFlix does not host or stream movies."
    )
