"""
FeelFlix - Watchmode Enrichment Service

Fetches supplementary streaming availability information.
"""

import logging
import os

import requests

logger = logging.getLogger(__name__)

WATCHMODE_BASE_URL = "https://api.watchmode.com/v1"
REQUEST_TIMEOUT = 12


def get_streaming_sources(watchmode_id, region="IN"):
    """Fetch streaming sources for a Watchmode title ID."""

    api_key = os.getenv("WATCHMODE_API_KEY")

    if not api_key or not watchmode_id:
        logger.warning("Watchmode API key or title ID is missing.")
        return []

    params = {
        "apiKey": api_key,
        "regions": region.upper(),
    }

    try:
        response = requests.get(
            f"{WATCHMODE_BASE_URL}/title/{watchmode_id}/sources/",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()

        if not isinstance(data, list):
            return []

        sources = []

        for item in data:
            sources.append({
                "name": item.get("name"),
                "type": item.get("type"),
                "region": item.get("region"),
                "web_url": item.get("web_url"),
                "format": item.get("format"),
                "price": item.get("price"),
            })

        return sources

    except requests.exceptions.RequestException as error:
        logger.error("Watchmode request failed: %s", error)
        return []

    except (ValueError, TypeError):
        logger.error("Watchmode returned invalid data.")
        return []
