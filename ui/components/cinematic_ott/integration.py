"""Map existing FeelFlix enrichment results into the OTT page contract."""

from copy import deepcopy
from urllib.parse import quote_plus
from app.services.enrichment.soundtrack_quality import filter_soundtrack_recordings


def build_ott_payload(movie, enrichment=None, watchmode=None):
    """Build OTT display data from already-fetched FeelFlix data."""

    result = deepcopy(movie) if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    # Optional structured credits: database values take priority over StreamX.
    credits = enrichment.get("credits")

    if isinstance(credits, dict):
        field_aliases = {
            "cast": ("cast", "actors", "Actors"),
            "directors": ("directors", "director", "Director"),
            "producers": ("producers", "producer", "Production"),
            "crew": ("crew", "writers", "Writer"),
        }
        empty_values = (None, "", "N/A", [], {})

        for field, aliases in field_aliases.items():
            database_value = next(
                (
                    result.get(alias)
                    for alias in aliases
                    if result.get(alias) not in empty_values
                ),
                None,
            )

            if database_value is not None:
                if result.get(field) in empty_values:
                    result[field] = database_value
                continue

            incoming = credits.get(field)
            if isinstance(incoming, list) and incoming:
                result[field] = incoming

        result["credits_status"] = credits.get("credits_status")
        result["credits_source"] = credits.get("credits_source")

    # OMDb supplies fallback metadata; database values remain primary.
    omdb = enrichment.get("omdb")
    if isinstance(omdb, dict):
        aliases = {
            "plot": "synopsis",
            "year": "year",
            "released": "released",
            "runtime": "runtime",
            "genre": "genres",
            "rated": "certificate",
            "imdb_rating": "imdb_rating",
            "imdb_votes": "imdb_votes",
            "actors": "actors",
            "director": "directors",
            "production": "producers",
        }

        for source, target in aliases.items():
            value = omdb.get(source)
            if value not in (None, "", "N/A", [], {}):
                if result.get(target) in (None, "", "N/A", [], {}):
                    result[target] = value

        # Use OMDb's full plot as an extended storyline fallback.
        # Never overwrite an existing FeelFlix storyline.
        omdb_plot = omdb.get("plot")
        if (
            omdb_plot not in (None, "", "N/A", [], {})
            and result.get("storyline") in (None, "", "N/A", [], {})
        ):
            result["storyline"] = omdb_plot

        if not result.get("title") and omdb.get("title"):
            result["title"] = omdb["title"]

        if not result.get("imdb_id") and omdb.get("imdb_id"):
            result["imdb_id"] = omdb["imdb_id"]

    # Keep YouTube candidates explicitly unverified unless the service
    # provides an affirmative official-verification flag.
    youtube = enrichment.get("youtube")
    if isinstance(youtube, dict):
        trailer_url = youtube.get("url")
        if trailer_url and not result.get("trailer_url"):
            result["trailer"] = {
                "url": trailer_url,
                "verified": youtube.get("verified_official") is True,
            }

    # MusicBrainz search results are discoveries, not confirmed
    # soundtrack associations.
    recordings = filter_soundtrack_recordings(enrichment.get("musicbrainz"))
    if isinstance(recordings, list) and not result.get("songs"):
        songs = []

        for recording in recordings:
            if not isinstance(recording, dict) or not recording.get("title"):
                continue

            artist = ", ".join(recording.get("artists") or [])
            search_terms = " ".join(
                value for value in (recording["title"], artist, result.get("title", ""))
                if value
            )
            listen_url = (
                "https://www.youtube.com/results?search_query="
                + quote_plus(search_terms)
            )

            songs.append({
                "title": recording["title"],
                "artist": artist,
                "url": listen_url,
                "verified": False,
            })

        result["songs"] = songs

    # Flatten normalized Watchmode categories into the provider shape
    # accepted by the OTT adapter.
    provider_groups = (
        watchmode.get("providers", {})
        if isinstance(watchmode, dict)
        else {}
    )

    providers = []

    category_map = {
        "flatrate": "subscription",
        "sub": "subscription",
        "subscription": "subscription",
        "rent": "rent",
        "buy": "buy",
        "free": "free",
        "ads": "ads",
    }

    if isinstance(provider_groups, dict):
        for category, items in provider_groups.items():
            provider_type = category_map.get(str(category).lower())
            if not provider_type or not isinstance(items, list):
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue

                providers.append({
                    "name": item.get("provider_name") or item.get("name"),
                    "type": provider_type,
                    "web_url": item.get("provider_url") or item.get("web_url"),
                    "logo_url": item.get("logo_url"),
                    "format": item.get("format"),
                    "price": item.get("price"),
                })

    return result, providers
