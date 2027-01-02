"""
FeelFlix - Movie Detail Service

Coordinates independent enrichment providers.
Does not modify the existing Movie model, chatbot,
recommendation engine, or database records.
"""

import logging

from app.services.enrichment.omdb_service import (
    get_omdb_movie_details,
)
from app.services.enrichment.youtube_service import (
    search_movie_trailer,
)
from app.services.enrichment.musicbrainz_service import (
    search_soundtrack_recordings,
)
from app.services.enrichment.watchmode_service import (
    get_streaming_sources,
)

logger = logging.getLogger(__name__)


def get_cinematic_enrichment(
    movie,
    imdb_id=None,
    watchmode_id=None,
    soundtrack_query=None,
    region="IN",
):
    """
    Collect supplementary cinematic metadata for a selected movie.

    Args:
        movie: Existing movie dictionary from FeelFlix.
        imdb_id: Optional verified IMDb ID.
        watchmode_id: Optional matched Watchmode title ID.
        soundtrack_query: Optional specific MusicBrainz search query.
        region: Streaming availability region.

    Returns:
        A separate enrichment dictionary.
    """

    if not isinstance(movie, dict):
        raise TypeError("movie must be a dictionary")

    title = movie.get("title")

    if not title:
        raise ValueError("Movie title is required")

    year = movie.get("release_year")

    enrichment = {
        "movie_title": title,
        "sources": {
            "omdb": None,
            "youtube": None,
            "musicbrainz": [],
            "watchmode": [],
        },
        "status": {},
    }

    # OMDb: supplementary movie metadata
    try:
        if imdb_id:
            enrichment["sources"]["omdb"] = (
                get_omdb_movie_details(
                    title=title,
                    year=year,
                    imdb_id=imdb_id,
                )
            )

        enrichment["status"]["omdb"] = "completed"
    except Exception:
        logger.exception("OMDb enrichment failed")
        enrichment["status"]["omdb"] = "failed"

    # YouTube: trailer candidate, not automatically verified
    try:
        enrichment["sources"]["youtube"] = search_movie_trailer(
            title=title,
            year=year,
        )
        enrichment["status"]["youtube"] = (
            "candidate_found"
            if enrichment["sources"]["youtube"]
            else "no_result"
        )
    except Exception:
        logger.exception("YouTube enrichment failed")
        enrichment["status"]["youtube"] = "failed"

    # MusicBrainz: only search when a specific query is supplied
    try:
        if soundtrack_query:
            enrichment["sources"]["musicbrainz"] = (
                search_soundtrack_recordings(soundtrack_query)
            )

        enrichment["status"]["musicbrainz"] = "completed"
    except Exception:
        logger.exception("MusicBrainz enrichment failed")
        enrichment["status"]["musicbrainz"] = "failed"

    # Watchmode: requires a separately matched Watchmode ID
    try:
        if watchmode_id:
            enrichment["sources"]["watchmode"] = (
                get_streaming_sources(
                    watchmode_id=watchmode_id,
                    region=region,
                )
            )

        enrichment["status"]["watchmode"] = "completed"
    except Exception:
        logger.exception("Watchmode enrichment failed")
        enrichment["status"]["watchmode"] = "failed"

    return enrichment
