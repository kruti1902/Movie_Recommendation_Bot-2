"""
FeelFlix - YouTube Enrichment Service

Searches for official movie trailers using YouTube Data API v3.
"""

import logging
import os
import re
from difflib import SequenceMatcher

import requests

logger = logging.getLogger(__name__)

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
REQUEST_TIMEOUT = 12


def _build_trailer_search_queries(title, year=None):
    """Build conservative alternative queries for movie trailer discovery."""
    if not title:
        return []

    year_text = str(year).strip()[:4] if year else ""
    base = " ".join(part for part in (str(title).strip(), year_text) if part)
    queries = [
        f"{base} official trailer",
        f"{base} movie trailer",
        f"{title.strip()} trailer",
    ]

    # Preserve order while removing duplicate queries.
    return list(dict.fromkeys(queries))


def _normalise_title(value):
    """Normalise a title for conservative YouTube result matching."""
    value = str(value or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def _matches_movie_title(movie_title, result_title):
    """Match the complete movie identity, allowing leading articles."""
    expected = _normalise_title(movie_title)
    candidate = _normalise_title(result_title)

    if not expected or not candidate:
        return False

    ignored_articles = {"the", "a", "an"}

    def title_words(value):
        words = value.split()
        while words and words[0] in ignored_articles:
            words.pop(0)
        return words

    expected_words = title_words(expected)
    candidate_words = title_words(candidate)

    if not expected_words or not candidate_words:
        return False

    # Remove known trailer descriptors before comparing movie identity.
    descriptors = {
        "official", "trailer", "teaser", "hd", "4k",
        "english", "hindi", "dubbed", "subtitled",
    }

    candidate_title_words = [
        word for word in candidate_words
        if word not in descriptors
    ]

    # Require exact movie-title identity; do not accept sequel subtitles.
    return candidate_title_words == expected_words


def _matches_movie_year(movie_year, result_title):
    """Reject trailer titles that explicitly identify a different release year."""
    if not movie_year:
        return True

    expected_year = str(movie_year).strip()[:4]
    if not expected_year.isdigit():
        return True

    result_years = re.findall(
        r"(?<!\d)(?:19|20)\d{2}(?!\d)",
        str(result_title or ""),
    )

    # Missing year in the YouTube title is not enough to reject a result.
    return not result_years or expected_year in result_years


def _is_trailer_result(result_title):
    """Reject full movies and unrelated video types."""
    text = _normalise_title(result_title)
    rejected_terms = {
        "full movie",
        "full film",
        "songs",
        "song",
        "jukebox",
        "scene",
        "scenes",
        "clip",
        "clips",
        "interview",
        "review",
        "reaction",
        "making",
        "behind the scenes",
        "audio",
        "lyrical",
        "lyric",
    }
    words = set(text.split())
    return not any(
        term in text for term in rejected_terms
    ) and not ({"full", "movie"} <= words)


def search_movie_trailer(title, year=None):
    """Find a relevant YouTube movie trailer using fallback queries."""

    api_key = os.getenv("YOUTUBE_API_KEY")

    if not api_key or not title:
        logger.warning("YouTube API key or movie title is missing.")
        return None

    for search_query in _build_trailer_search_queries(title, year):
        params = {
            "key": api_key,
            "part": "snippet",
            "q": search_query,
            "type": "video",
            "maxResults": 10,
            "videoEmbeddable": "true",
            "safeSearch": "strict",
        }

        try:
            response = requests.get(
                YOUTUBE_SEARCH_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()

        except requests.exceptions.RequestException as error:
            logger.error("YouTube API request failed: %s", error)
            return None

        except ValueError:
            logger.error("YouTube API returned invalid JSON.")
            return None

        for item in data.get("items", []):
            video_id = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {})
            result_title = snippet.get("title") or ""

            if not video_id:
                continue

            if not _matches_movie_title(title, result_title):
                continue

            if not _matches_movie_year(year, result_title):
                continue

            if not _is_trailer_result(result_title):
                continue

            return {
                "video_id": video_id,
                "title": result_title,
                "channel": snippet.get("channelTitle"),
                "published_at": snippet.get("publishedAt"),
                "thumbnail": (
                    snippet.get("thumbnails", {})
                    .get("high", {})
                    .get("url")
                ),
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "embed_url": f"https://www.youtube.com/embed/{video_id}",
                "verified_official": False,
            }

    return None



def search_movie_trailer_cached(title, year=None):
    """Cache YouTube trailer searches without changing the original search."""

    if not title:
        return None

    import hashlib
    import json

    try:
        import redis
    except ImportError:
        logger.warning("Redis package unavailable; using YouTube directly.")
        return search_movie_trailer(title, year)

    cache_identity = (
        f"{_normalise_title(title)}:{year or ''}"
    )
    cache_hash = hashlib.sha256(
        cache_identity.encode("utf-8")
    ).hexdigest()
    cache_key = f"feelflix:youtube:trailer:v2:{cache_hash}"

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
        logger.warning(
            "YouTube Redis cache read failed; using live search.",
            exc_info=True,
        )

    result = search_movie_trailer(title, year)

    try:
        ttl = 30 * 24 * 60 * 60 if result else 24 * 60 * 60
        client.setex(
            cache_key,
            ttl,
            json.dumps(result),
        )
    except Exception:
        logger.warning(
            "YouTube Redis cache write failed.",
            exc_info=True,
        )

    return result
