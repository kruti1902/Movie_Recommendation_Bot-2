"""
FeelFlix - Watchmode Title Matching

Matches an existing FeelFlix movie to a Watchmode title.
Does not assume TMDB IDs and Watchmode IDs are interchangeable.
"""

import logging
import os
import re

import requests

logger = logging.getLogger(__name__)

WATCHMODE_SEARCH_URL = "https://api.watchmode.com/v1/search/"
REQUEST_TIMEOUT = 12


def _normalise_title(value):
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def find_watchmode_title(title, year=None, tmdb_id=None):
    """Return a confidently matched Watchmode movie or None."""

    api_key = os.getenv("WATCHMODE_API_KEY")

    if not api_key or not title:
        return None

    if tmdb_id is not None:
        search_field = "tmdb_movie_id"
        search_value = str(tmdb_id)
    else:
        search_field = "name"
        search_value = title.strip()

    params = {
        "search_field": search_field,
        "search_value": search_value,
        "types": "movie",
    }

    headers = {
        "X-API-Key": api_key,
        "Accept": "application/json",
    }

    try:
        response = requests.get(
            WATCHMODE_SEARCH_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()
        candidates = data.get("title_results", [])

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue

            if candidate.get("type") != "movie":
                continue

            # For TMDB searches, require the returned ID to match.
            if tmdb_id is not None:
                if str(candidate.get("tmdb_id")) != str(tmdb_id):
                    continue

            # For title searches, require an exact normalised title.
            else:
                if _normalise_title(candidate.get("name")) != _normalise_title(title):
                    continue

            candidate_year = candidate.get("year")

            if year and candidate_year:
                try:
                    if int(candidate_year) != int(year):
                        continue
                except (TypeError, ValueError):
                    continue

            return {
                "watchmode_id": candidate.get("id"),
                "title": candidate.get("name"),
                "year": candidate_year,
                "tmdb_id": candidate.get("tmdb_id"),
                "imdb_id": candidate.get("imdb_id"),
                "type": candidate.get("type"),
            }

        return None

    except requests.exceptions.RequestException:
        logger.exception("Watchmode title search failed")
        return None

    except (ValueError, TypeError):
        logger.exception("Invalid Watchmode search response")
        return None
