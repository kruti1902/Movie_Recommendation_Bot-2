"""Resolve optional cinematic credits for the FeelFlix OTT page."""

import logging

from app.services.enrichment.streamx_service import (
    search_movie,
    get_movie_credits,
)
from app.services.enrichment.credits_normalizer import (
    normalise_credits,
    add_omdb_fallback,
)

logger = logging.getLogger(__name__)


def resolve_cinematic_credits(movie, omdb=None):
    """Resolve StreamX credits with OMDb as a text-only fallback."""

    movie = movie if isinstance(movie, dict) else {}
    title = movie.get("title")
    year = movie.get("release_year") or movie.get("year")

    credits = normalise_credits(None)
    raw = None

    # Prefer an IMDb ID already resolved by OMDb.
    imdb_id = omdb.get("imdb_id") if isinstance(omdb, dict) else None

    # Otherwise, search StreamX and validate title/year.
    if not imdb_id and title:
        match = search_movie(title, year)
        if match:
            imdb_id = match.get("imdb_id")

    if imdb_id:
        try:
            raw = get_movie_credits(imdb_id)
            credits = normalise_credits(raw)
        except Exception:
            logger.exception("Cinematic credits lookup failed")

    streamx_count = sum(
        len(credits.get(key, []))
        for key in ("cast", "directors", "producers", "crew")
    )

    credits = add_omdb_fallback(credits, omdb)

    final_count = sum(
        len(credits.get(key, []))
        for key in ("cast", "directors", "producers", "crew")
    )

    if streamx_count and final_count > streamx_count:
        status = "partial"
    elif streamx_count:
        status = "streamx"
    elif final_count:
        status = "omdb_fallback"
    else:
        status = "unavailable"

    credits["credits_status"] = status
    credits["imdb_id"] = imdb_id

    return credits
