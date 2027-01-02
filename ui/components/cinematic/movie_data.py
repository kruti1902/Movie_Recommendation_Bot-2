"""Movie-specific data preparation for FeelFlix cinematic pages.

This module is independent of the chatbot and recommendation pipeline.
It accepts an already-selected movie and optionally enriches it using
the existing TMDB service when credentials are configured.
"""

from copy import deepcopy


def _has_value(value):
    return value is not None and value != "" and value != [] and value != {}


def _configured_tmdb_key():
    try:
        from app.config import settings
        return bool(getattr(settings, "TMDB_API_KEY", None))
    except Exception:
        return False


def prepare_movie_data(movie, region="IN"):
    """Prepare cinematic-page data for one selected movie.

    Existing database information remains the primary source.
    External enrichment is optional and never blocks the page.
    """

    if not isinstance(movie, dict) or not movie.get("title"):
        return None

    data = deepcopy(movie)

    data.setdefault("overview", None)
    data.setdefault("storyline", None)
    data.setdefault("tagline", None)
    data.setdefault("genres", [])
    data.setdefault("cast", [])
    data.setdefault("director", [])
    data.setdefault("videos", [])
    data.setdefault("cinematic_providers", None)

    data["cinematic_story"] = (
        data.get("storyline")
        or data.get("overview")
    )

    data["cinematic_source"] = "FeelFlix database"

    tmdb_id = data.get("tmdb_id")

    if not tmdb_id or not _configured_tmdb_key():
        return data

    try:
        from app.services.tmdb_service import (
            get_complete_movie_details,
            get_tmdb_watch_providers,
        )

        enriched = get_complete_movie_details(tmdb_id)

        if isinstance(enriched, dict):
            for field in (
                "tagline",
                "overview",
                "release_year",
                "runtime",
                "genres",
                "rating",
                "vote_count",
                "poster_path",
                "backdrop_path",
                "cast",
                "director",
                "videos",
            ):
                if _has_value(enriched.get(field)):
                    if field in ("cast", "director", "videos"):
                        data[field] = enriched[field]
                    elif not _has_value(data.get(field)):
                        data[field] = enriched[field]

            data["cinematic_source"] = (
                "FeelFlix database + TMDB enrichment"
            )

        providers = get_tmdb_watch_providers(
            tmdb_id,
            region=region,
        )

        if isinstance(providers, dict):
            data["cinematic_providers"] = providers

    except Exception:
        # Enrichment failure must never prevent the movie page opening.
        pass

    data["cinematic_story"] = (
        data.get("storyline")
        or data.get("overview")
    )

    return data
