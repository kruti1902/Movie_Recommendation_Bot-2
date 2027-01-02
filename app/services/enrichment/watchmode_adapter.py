"""
FeelFlix - Watchmode Response Adapter

Normalizes Watchmode sources without modifying TMDB data
or the existing streaming UI.
"""


def normalize_watchmode_sources(sources, region="IN"):
    """Convert Watchmode sources into FeelFlix provider categories."""

    result = {
        "region": region.upper(),
        "providers": {
            "flatrate": [],
            "rent": [],
            "buy": [],
            "free": [],
            "ads": [],
        },
        "source": "Watchmode",
    }

    if not isinstance(sources, list):
        return result

    category_mapping = {
        "sub": "flatrate",
        "subscription": "flatrate",
        "rent": "rent",
        "buy": "buy",
        "free": "free",
        "ads": "ads",
    }

    seen = set()

    for source in sources:
        if not isinstance(source, dict):
            continue

        source_region = source.get("region")

        if source_region and source_region.upper() != region.upper():
            continue

        category = category_mapping.get(
            str(source.get("type") or "").lower()
        )

        name = source.get("name")

        if not category or not name:
            continue

        deduplication_key = (
            category,
            str(name).strip().lower(),
            source.get("web_url"),
        )

        if deduplication_key in seen:
            continue

        seen.add(deduplication_key)

        result["providers"][category].append({
            "provider_name": name,
            "provider_url": source.get("web_url"),
            "format": source.get("format"),
            "price": source.get("price"),
        })

    return result
