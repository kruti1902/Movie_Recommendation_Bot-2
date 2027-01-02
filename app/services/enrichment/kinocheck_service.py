"""
FeelFlix - KinoCheck Enrichment Service

Fetches movie trailer candidates using TMDB or IMDb identifiers.
"""

import hashlib
import json
import logging
import os

import requests

logger = logging.getLogger(__name__)

KINO_CHECK_URL = "https://api.kinocheck.com/movies"
REQUEST_TIMEOUT = 12


def get_kinocheck_trailer(tmdb_id=None, imdb_id=None, language="en"):
    """Fetch a movie trailer from KinoCheck using an external movie ID."""

    if not tmdb_id and not imdb_id:
        return None

    params = {"language": language}

    if tmdb_id:
        params["tmdb_id"] = str(tmdb_id)
    else:
        params["imdb_id"] = str(imdb_id)

    api_key = os.getenv("KINO_CHECK_API_KEY")

    headers = {"Accept": "application/json"}

    if api_key:
        headers.update({
            "X-Api-Key": api_key,
            "X-Api-Host": "api.kinocheck.com",
        })

    try:
        response = requests.get(
            KINO_CHECK_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()

    except requests.exceptions.RequestException:
        logger.exception("KinoCheck request failed.")
        return None

    except ValueError:
        logger.exception("KinoCheck returned invalid JSON.")
        return None

    if not isinstance(data, dict):
        return None

    trailer = _select_kinocheck_trailer(data)

    if trailer is None:
        return None

    video_id = trailer["youtube_video_id"]

    return {
        "video_id": video_id,
        "title": trailer.get("title") or data.get("title"),
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "embed_url": f"https://www.youtube.com/embed/{video_id}",
        "thumbnail": trailer.get("thumbnail"),
        "source": "KinoCheck",
        "verified_official": True,
    }


def get_kinocheck_trailer_cached(
    tmdb_id=None,
    imdb_id=None,
    language="en",
):
    """Cache KinoCheck lookups in Redis."""

    if not tmdb_id and not imdb_id:
        return None

    identity = f"{tmdb_id or ''}:{imdb_id or ''}:{language}"

    cache_hash = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    cache_key = f"feelflix:kinocheck:trailer:v1:{cache_hash}"

    try:
        import redis
    except ImportError:
        return get_kinocheck_trailer(
            tmdb_id=tmdb_id,
            imdb_id=imdb_id,
            language=language,
        )

    client = redis.from_url(
        os.getenv("REDIS_URL") or "redis://localhost:6379/0",
        socket_connect_timeout=2,
        socket_timeout=2,
    )

    try:
        cached = client.get(cache_key)
        if cached is not None:
            return json.loads(cached)
    except Exception:
        logger.warning("KinoCheck Redis cache read failed.", exc_info=True)

    result = get_kinocheck_trailer(
        tmdb_id=tmdb_id,
        imdb_id=imdb_id,
        language=language,
    )

    try:
        ttl = 30 * 24 * 60 * 60 if result else 24 * 60 * 60
        client.setex(cache_key, ttl, json.dumps(result))
    except Exception:
        logger.warning("KinoCheck Redis cache write failed.", exc_info=True)

    return result


def _select_kinocheck_trailer(data):
    """Select a valid trailer from KinoCheck's trailer or videos fields."""

    if not isinstance(data, dict):
        return None

    trailer = data.get("trailer")

    if not isinstance(trailer, dict):
        trailer = None

    if trailer is None:
        videos = data.get("videos")

        if not isinstance(videos, list):
            return None

        trailer = next(
            (
                video
                for video in videos
                if isinstance(video, dict)
                and isinstance(video.get("categories"), list)
                and any(
                    isinstance(category, str)
                    and category.casefold() == "trailer"
                    for category in video["categories"]
                )
            ),
            None,
        )

    if not isinstance(trailer, dict):
        return None

    video_id = trailer.get("youtube_video_id")

    if (
        not isinstance(video_id, str)
        or len(video_id) != 11
        or any(
            character not in
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
            for character in video_id
        )
    ):
        return None

    return trailer
