"""
FeelFlix - MusicBrainz Enrichment Service

Fetches supplementary recording and artist metadata.
"""

import logging
import time

import requests

logger = logging.getLogger(__name__)

MUSICBRAINZ_BASE_URL = "https://musicbrainz.org/ws/2"
REQUEST_TIMEOUT = 12

# MusicBrainz requires a descriptive User-Agent.
USER_AGENT = "FeelFlix/1.0 (movie metadata enrichment)"


def search_soundtrack_recordings(query, limit=10):
    """Search MusicBrainz recordings using a supplied soundtrack query."""

    if not query or not query.strip():
        return []

    params = {
        "query": query.strip(),
        "fmt": "json",
        "limit": max(1, min(int(limit), 25)),
    }

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }

    try:
        response = requests.get(
            f"{MUSICBRAINZ_BASE_URL}/recording",
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()
        recordings = []

        for item in data.get("recordings", []):
            artists = [
                artist.get("name")
                for artist in item.get("artist-credit", [])
                if isinstance(artist, dict) and artist.get("name")
            ]

            recordings.append({
                "recording_id": item.get("id"),
                "title": item.get("title"),
                "length_ms": item.get("length"),
                "artists": artists,
                "disambiguation": item.get("disambiguation"),
            })

        return recordings

    except requests.exceptions.RequestException as error:
        logger.error("MusicBrainz request failed: %s", error)
        return []

    except (ValueError, TypeError):
        logger.error("MusicBrainz returned invalid data.")
        return []


def search_soundtrack_recordings_expanded(
    query,
    limit=200,
    page_size=100,
):
    """Fetch bounded, paginated MusicBrainz recording discoveries."""

    if not isinstance(query, str) or not query.strip():
        return []

    try:
        max_results = max(1, min(int(limit), 500))
        batch_size = max(1, min(int(page_size), 100))
    except (TypeError, ValueError):
        return []

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }

    recordings = []
    seen_ids = set()
    offset = 0

    while offset < max_results:
        request_limit = min(batch_size, max_results - offset)

        params = {
            "query": query.strip(),
            "fmt": "json",
            "limit": request_limit,
            "offset": offset,
        }

        if offset:
            time.sleep(1)

        try:
            response = requests.get(
                f"{MUSICBRAINZ_BASE_URL}/recording",
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()

            items = data.get("recordings", [])
            if not isinstance(items, list) or not items:
                break

            items = items[:request_limit]

            for item in items:
                if not isinstance(item, dict):
                    continue

                recording_id = item.get("id")
                if recording_id and recording_id in seen_ids:
                    continue

                if recording_id:
                    seen_ids.add(recording_id)

                artists = [
                    artist.get("name")
                    for artist in item.get("artist-credit", [])
                    if isinstance(artist, dict) and artist.get("name")
                ]

                if item.get("title"):
                    recordings.append({
                        "recording_id": recording_id,
                        "title": item.get("title"),
                        "length_ms": item.get("length"),
                        "artists": artists,
                        "disambiguation": item.get("disambiguation"),
                    })

            offset += len(items)

            if len(items) < request_limit:
                break

        except requests.exceptions.RequestException as error:
            logger.error("MusicBrainz expanded search failed: %s", error)
            break
        except (ValueError, TypeError):
            logger.error("MusicBrainz returned invalid expanded data.")
            break

    return recordings
