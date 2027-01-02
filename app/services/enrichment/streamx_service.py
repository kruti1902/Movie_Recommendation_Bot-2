"""Optional StreamX credits provider for FeelFlix.

Uses IMDb IDs to retrieve structured movie credits.
Does not modify movie records or recommendation results.
"""

import logging

import requests

logger = logging.getLogger(__name__)

STREAMX_BASE_URL = "https://api.streamx.qzz.io"
REQUEST_TIMEOUT = 15


def search_movie(title, year=None):
    """Find an exact title/year match and return its IMDb ID."""

    if not isinstance(title, str) or not title.strip():
        return None

    try:
        response = requests.get(
            f"{STREAMX_BASE_URL}/search",
            params={"q": title.strip(), "type": "movie"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            return None

        candidates = data.get("metas", [])
        if not isinstance(candidates, list):
            return None

        wanted_title = " ".join(title.casefold().split())
        wanted_year = str(year).strip()[:4] if year else None

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue

            candidate_title = candidate.get("name")
            candidate_year = candidate.get("releaseInfo")
            imdb_id = candidate.get("id")

            if not isinstance(candidate_title, str) or not imdb_id:
                continue

            actual_title = " ".join(candidate_title.casefold().split())

            if actual_title != wanted_title:
                continue

            if wanted_year and str(candidate_year or "")[:4] != wanted_year:
                continue

            if not str(imdb_id).startswith("tt"):
                continue

            return {
                "imdb_id": imdb_id,
                "title": candidate_title,
                "year": candidate_year,
            }

        return None

    except requests.exceptions.RequestException as error:
        logger.warning("StreamX movie search failed: %s", error)
        return None
    except ValueError:
        logger.warning("StreamX movie search returned invalid JSON.")
        return None


def get_movie_credits(imdb_id):
    """Retrieve credits for a specific IMDb movie ID."""

    if (
        not isinstance(imdb_id, str)
        or not imdb_id.startswith("tt")
    ):
        return None

    try:
        response = requests.get(
            f"{STREAMX_BASE_URL}/credits/movie/{imdb_id}",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            return None

        # Never accept credits for a different movie.
        if data.get("id") != imdb_id or data.get("ok") is not True:
            logger.warning(
                "StreamX credits response did not match IMDb ID %s.",
                imdb_id,
            )
            return None

        return data

    except requests.exceptions.RequestException as error:
        logger.warning("StreamX credits request failed: %s", error)
        return None
    except ValueError:
        logger.warning("StreamX credits returned invalid JSON.")
        return None
