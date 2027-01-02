"""
FeelFlix - OMDb Enrichment Service

Fetches supplementary movie metadata.
Independent of the existing recommendation pipeline.
"""

import logging
import os

import requests

logger = logging.getLogger(__name__)

OMDB_BASE_URL = "https://www.omdbapi.com/"
REQUEST_TIMEOUT = 12


def get_omdb_movie_details(title, year=None, imdb_id=None):
    """Fetch movie details from OMDb."""

    api_key = os.getenv("OMDB_API_KEY")

    if not api_key:
        logger.warning("OMDB_API_KEY is not configured.")
        return None

    if not imdb_id and not title:
        return None

    params = {
        "apikey": api_key,
        "plot": "full",
        "r": "json",
    }

    if imdb_id:
        params["i"] = imdb_id
    else:
        params["t"] = title.strip()

    if year:
        params["y"] = year

    try:
        response = requests.get(
            OMDB_BASE_URL,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        result = response.json()

        if result.get("Response") != "True":
            logger.info("OMDb returned no matching movie.")
            return None

        return {
            "imdb_id": result.get("imdbID"),
            "title": result.get("Title"),
            "year": result.get("Year"),
            "plot": result.get("Plot"),
            "rated": result.get("Rated"),
            "released": result.get("Released"),
            "runtime": result.get("Runtime"),
            "genre": result.get("Genre"),
            "director": result.get("Director"),
            "actors": result.get("Actors"),
            "awards": result.get("Awards"),
            "imdb_rating": result.get("imdbRating"),
            "imdb_votes": result.get("imdbVotes"),
            "box_office": result.get("BoxOffice"),
            "production": result.get("Production"),
        }

    except requests.exceptions.RequestException as error:
        logger.error("OMDb request failed: %s", error)
        return None

    except ValueError:
        logger.error("OMDb returned invalid JSON.")
        return None
