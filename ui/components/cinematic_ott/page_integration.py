"""Connect existing FeelFlix enrichment services to the OTT renderer."""

import logging
import os

from app.services.enrichment.watchmode_matching import find_watchmode_title
from app.services.enrichment.watchmode_service import get_streaming_sources
from app.services.enrichment.watchmode_adapter import normalize_watchmode_sources

from ui.components.cinematic.enrichment import get_optional_cinematic_enrichment

from .integration import build_ott_payload
from .page import render_ott_movie_page

logger = logging.getLogger(__name__)


def display_feelflix_ott_page(movie):
    """Render OTT details using already-selected FeelFlix movie data."""

    if not isinstance(movie, dict) or not movie:
        raise ValueError("A valid selected movie is required.")

    # Fetch optional enrichment exactly once.
    enrichment = get_optional_cinematic_enrichment(movie)

    # Fetch Watchmode availability independently and optionally.
    watchmode = None

    if os.getenv("WATCHMODE_API_KEY") and movie.get("title"):
        try:
            matched = find_watchmode_title(
                title=movie["title"],
                year=movie.get("release_year") or movie.get("year"),
                tmdb_id=movie.get("tmdb_id"),
            )

            if matched and matched.get("watchmode_id"):
                sources = get_streaming_sources(
                    watchmode_id=matched["watchmode_id"],
                    region="IN",
                )
                watchmode = normalize_watchmode_sources(
                    sources,
                    region="IN",
                )

        except Exception:
            logger.exception("OTT Watchmode lookup failed.")

    payload, providers = build_ott_payload(
        movie,
        enrichment=enrichment,
        watchmode=watchmode,
    )

    render_ott_movie_page(
        payload,
        providers=providers,
    )
