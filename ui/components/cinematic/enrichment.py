"""Optional cinematic enrichment for selected FeelFlix movies."""

import logging
import os

from app.services.enrichment.omdb_service import get_omdb_movie_details
from app.services.enrichment.youtube_service import search_movie_trailer_cached
from app.services.enrichment.musicbrainz_service import search_soundtrack_recordings_expanded


logger = logging.getLogger(__name__)


def get_optional_cinematic_enrichment(movie):
    """Fetch independent enrichment data without modifying the movie."""

    if not isinstance(movie, dict) or not movie.get("title"):
        return {}

    title = movie["title"]
    year = movie.get("release_year")

    result = {
        "omdb": None,
        "youtube": None,
        "musicbrainz": [],
        "status": {},
    }

    # OMDb: title/year lookup; IMDb ID is not required.
    try:
        result["omdb"] = get_omdb_movie_details(
            title=title,
            year=year,
        )
        result["status"]["omdb"] = (
            "completed" if result["omdb"] else "unavailable"
        )
    except Exception:
        logger.exception("OMDb enrichment failed")
        result["status"]["omdb"] = "failed"

    # Trailer priority: KinoCheck -> YouTube API -> TMDB.
    try:
        result["youtube"] = _get_additional_movie_trailer_with_resolved_id(movie)
        result["status"]["trailer"] = (
            f"candidate_found:{result['youtube'].get('source')}"
            if result["youtube"]
            else "unavailable"
        )
    except Exception:
        logger.exception("KinoCheck enrichment failed")
        result["status"]["trailer"] = "failed"

    # Priority 2: Existing cached YouTube API search.
    if not result["youtube"]:
        try:
            if os.getenv("YOUTUBE_API_KEY"):
                result["youtube"] = search_movie_trailer_cached(
                    title=title,
                    year=year,
                )

            result["status"]["youtube"] = (
                "candidate_found" if result["youtube"] else "unavailable"
            )
            if result["youtube"]:
                result["status"]["trailer"] = "candidate_found:YouTube"
        except Exception:
            logger.exception("YouTube enrichment failed")
            result["status"]["youtube"] = "failed"

    else:
        result["status"]["youtube"] = "skipped"

    # Priority 3: Existing TMDB videos as the final fallback.
    if not result["youtube"]:
        try:
            result["youtube"] = _get_tmdb_movie_trailer(movie)
            if result["youtube"]:
                result["status"]["trailer"] = "candidate_found:TMDB"
            elif result["status"].get("trailer") != "failed":
                result["status"]["trailer"] = "unavailable"
        except Exception:
            logger.exception("TMDB trailer fallback failed")
            result["status"]["trailer"] = "failed"

    # MusicBrainz: discovery only, not verified film associations.
    try:
        result["musicbrainz"] = search_soundtrack_recordings_expanded(
            f'"{title}" soundtrack',
            limit=200,
            page_size=100,
        )
        result["status"]["musicbrainz"] = (
            "results_found"
            if result["musicbrainz"]
            else "unavailable_or_no_results"
        )
    except Exception:
        logger.exception("MusicBrainz enrichment failed")
        result["status"]["musicbrainz"] = "failed"

    return result


# END OPTIONAL CINEMATIC ENRICHMENT


# --------------------------------------------------
# ADDITIONAL TRAILER PROVIDERS
# --------------------------------------------------

def _get_additional_movie_trailer(movie):
    """Resolve a trailer from KinoCheck only."""

    from app.services.enrichment.kinocheck_service import (
        get_kinocheck_trailer_cached,
    )

    try:
        trailer = get_kinocheck_trailer_cached(
            tmdb_id=movie.get("tmdb_id"),
            imdb_id=movie.get("imdb_id"),
        )
        if isinstance(trailer, dict) and trailer.get("video_id"):
            return trailer
    except Exception:
        logger.exception("KinoCheck enrichment failed")

    return None


def _get_tmdb_movie_trailer(movie):
    """Use an already-fetched TMDB trailer as the final fallback."""

    for video in movie.get("videos") or []:
        if not isinstance(video, dict):
            continue

        if video.get("type") != "Trailer":
            continue

        if video.get("site") not in (None, "YouTube"):
            continue

        video_id = video.get("key") or video.get("video_id")
        if not video_id:
            continue

        return {
            "video_id": video_id,
            "title": video.get("name") or f"{movie.get('title')} Trailer",
            "url": video.get("url"),
            "source": "TMDB",
            "verified_official": False,
        }

    return None


# --------------------------------------------------
# ADDITIVE TMDB ID RESOLUTION
# --------------------------------------------------

def resolve_cinematic_tmdb_id(movie):
    """
    Resolve a missing TMDB ID using an exact database
    title/year match. Does not modify the selected movie.
    """

    if not isinstance(movie, dict):
        return None

    existing_id = movie.get("tmdb_id")
    if existing_id:
        return existing_id

    title = movie.get("title")
    year = movie.get("release_year")

    if not title or not year:
        return None

    try:
        from sqlalchemy import func
        from app.db import SessionLocal
        from app.models import Movie

        with SessionLocal() as db:
            matches = (
                db.query(Movie.tmdb_id)
                .filter(
                    func.lower(func.trim(Movie.title))
                    == title.strip().lower(),
                    Movie.release_year == year,
                    Movie.tmdb_id.isnot(None),
                )
                .distinct()
                .limit(2)
                .all()
            )

        if len(matches) == 1:
            return matches[0][0]

        if len(matches) > 1:
            logger.warning(
                "Ambiguous TMDB ID match for %s (%s).",
                title,
                year,
            )

    except Exception:
        logger.exception("TMDB ID resolution failed.")

    return None


# --------------------------------------------------


# --------------------------------------------------
# ADDITIVE TRAILER LOOKUP WITH TMDB ID RESOLUTION
# --------------------------------------------------

def _get_additional_movie_trailer_with_resolved_id(movie):
    """Use a resolved TMDB ID without modifying the selected movie."""

    if not isinstance(movie, dict):
        return None

    resolved_id = resolve_cinematic_tmdb_id(movie)

    trailer_movie = dict(movie)

    if resolved_id:
        trailer_movie["tmdb_id"] = resolved_id

    return _get_additional_movie_trailer(trailer_movie)
