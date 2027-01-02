"""Main streaming-platform-style layout for FeelFlix cinematic pages."""

import logging
from pathlib import Path

from dotenv import load_dotenv

import streamlit as st

# Load project environment variables for optional cinematic services.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

from ui.components.cinematic.enrichment import (
    get_optional_cinematic_enrichment,
)
from app.services.enrichment.cinematic_credits_resolver import (
    resolve_cinematic_credits,
)
from ui.components.cinematic_ott.integration import (
    build_ott_payload,
)
from ui.components.cinematic_ott.page import (
    render_ott_movie_page,
)
from ui.components.cinematic.cinematic_hero import (
    display_cinematic_hero,
)
from ui.components.cinematic.cinematic_details import (
    display_overview_section,
    display_story_section,
)
from ui.components.cinematic.cinematic_people import (
    display_cast_crew_section,
    display_actors_section,
    display_directors_section,
)
from ui.components.cinematic.cinematic_media import (
    display_music_section,
    display_reviews_section,
)

logger = logging.getLogger(__name__)


def _render_section(section_name, renderer, movie, enrichment):
    """Render a section without allowing one failure to break the page."""
    try:
        renderer(movie, enrichment)
    except Exception:
        logger.exception(
            "Cinematic section failed: %s",
            section_name,
        )
        st.warning(
            f"{section_name} information could not be displayed."
        )


def display_cinematic_layout(movie, streaming_renderer=None):
    """
    Display the premium OTT movie page using existing FeelFlix data.

    Enrichment and Watchmode are each fetched at most once.
    This function does not select movies or alter recommendation logic.
    """

    if not isinstance(movie, dict):
        st.warning("Movie information is unavailable.")
        return

    # Fetch optional enrichment once.
    try:
        enrichment = get_optional_cinematic_enrichment(movie)
    except Exception:
        logger.exception("Cinematic enrichment failed.")
        enrichment = {}

    if not isinstance(enrichment, dict):
        enrichment = {}

    # Optional structured cast and crew enrichment.
    try:
        enrichment["credits"] = resolve_cinematic_credits(
            movie,
            omdb=enrichment.get("omdb"),
        )
    except Exception:
        logger.exception("Cinematic credits enrichment failed.")
        enrichment["credits"] = {}

    # Fetch optional Watchmode data once.
    watchmode = {}
    if streaming_renderer is not None:
        try:
            result = streaming_renderer(movie)
            if isinstance(result, dict):
                watchmode = result
        except Exception:
            logger.exception("Streaming availability lookup failed.")

    # Reuse the existing OTT adapter and renderer.
    try:
        payload, providers = build_ott_payload(
            movie,
            enrichment=enrichment,
            watchmode=watchmode,
        )
        render_ott_movie_page(
            payload,
            providers=providers,
        )
    except Exception:
        logger.exception("OTT movie page rendering failed.")
        st.error("The movie details page could not be displayed.")

