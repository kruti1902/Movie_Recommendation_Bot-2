"""Maps existing FeelFlix data onto the fields the UI needs."""

from urllib.parse import urlparse

ALIASES = {
    "title": ("title", "Title", "name"),
    "year": ("release_year", "year", "Year"),
    "released": ("release_date", "Released"),
    "runtime": ("runtime", "Runtime", "runtime_minutes"),
    "language": ("language", "Language", "original_language"),
    "genres": ("genres", "Genre", "genre"),
    "certificate": ("content_rating", "certificate", "Rated"),
    "tagline": ("tagline",),
    "synopsis": ("overview", "synopsis", "description", "Plot"),
    "story": ("storyline", "extended_plot", "full_plot"),
    "imdb": ("imdb_rating", "imdbRating"),
    "rating": ("feelflix_rating", "vote_average", "rating"),
    "votes": ("imdb_votes", "imdbVotes", "vote_count"),
    "poster": ("poster_url", "poster", "Poster", "poster_path"),
    "backdrop": ("backdrop_url", "backdrop", "backdrop_path"),
    "trailer": ("trailer_url", "trailer"),
    "cast": ("cast", "actors", "Actors"),
    "directors": ("directors", "director", "Director"),
    "producers": ("producers", "producer", "Production"),
    "crew": ("crew", "writers", "Writer"),
    "songs": ("songs", "soundtrack", "music"),
    "reviews": ("reviews",),
}

EMPTY = (None, "", "N/A", [], {})


def as_dict(obj):
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj

    for method in ("model_dump", "dict", "_asdict"):
        converter = getattr(obj, method, None)
        if callable(converter):
            return converter()

    try:
        return {
            key: value
            for key, value in vars(obj).items()
            if not key.startswith("_")
        }
    except TypeError:
        return {}


def pick(data, *keys):
    for key in keys:
        value = data.get(key)
        if value not in EMPTY:
            return value
    return None


def safe_url(value):
    """Only absolute HTTP(S) links and images are rendered."""
    if not isinstance(value, str):
        return None

    parsed = urlparse(value.strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None

    return value.strip()


def people(value):
    if isinstance(value, str):
        value = value.split(",")
    elif isinstance(value, dict):
        value = [value]

    output = []

    for item in value or []:
        data = {"name": item} if isinstance(item, str) else as_dict(item)
        name = str(pick(data, "name", "actor") or "").strip()

        if name and name != "N/A":
            output.append({
                "name": name,
                "role": pick(data, "character", "role", "job"),
                "image": safe_url(
                    pick(data, "image_url", "profile_url", "photo", "image")
                ),
            })

    return output


def normalise(movie, enrichment=None):
    data = {
        key: value
        for key, value in as_dict(movie).items()
        if value not in EMPTY
    }

    enrichment_data = as_dict(enrichment)
    data.update({
        key: value
        for key, value in enrichment_data.items()
        if value not in EMPTY and key not in data
    })

    result = {
        field: pick(data, *keys)
        for field, keys in ALIASES.items()
    }

    genres = result["genres"] or []
    if isinstance(genres, str):
        genres = genres.split(",")
    elif isinstance(genres, dict):
        genres = [genres]

    result["genres"] = [
        str(
            as_dict(genre).get("name", "")
            if isinstance(genre, dict)
            else genre
        ).strip()
        for genre in genres
    ]
    result["genres"] = [genre for genre in result["genres"] if genre]

    runtime = result["runtime"]
    if isinstance(runtime, (int, float)) and runtime > 0:
        result["runtime"] = f"{int(runtime)} min"

    for key in ("cast", "directors", "producers", "crew"):
        result[key] = people(result[key])

    trailer = result["trailer"]
    verified = data.get("trailer_verified") is True

    if isinstance(trailer, dict):
        verified = trailer.get("verified") is True
        trailer = pick(trailer, "url", "watch_url")

    result["trailer"] = safe_url(trailer)
    result["trailer_verified"] = verified
    result["poster"] = safe_url(result["poster"])
    result["backdrop"] = safe_url(result["backdrop"])

    return result


GROUPS = {
    "sub": "Subscription",
    "subscription": "Subscription",
    "rent": "Rent",
    "buy": "Buy",
    "purchase": "Buy",
    "free": "Free",
    "ads": "Free with Ads",
}


def group_providers(providers):
    if isinstance(providers, dict):
        providers = pick(providers, "sources", "providers", "results")

    groups = {
        name: {}
        for name in (
            "Subscription",
            "Rent",
            "Buy",
            "Free",
            "Free with Ads",
        )
    }

    for raw in providers or []:
        data = as_dict(raw)
        name = pick(data, "name", "provider_name")
        group_type = str(
            pick(data, "type", "availability_type") or ""
        ).lower()
        group = GROUPS.get(group_type)

        if not name or not group:
            continue

        item = {
            "name": str(name),
            "logo": safe_url(
                pick(data, "logo_url", "logo_100px", "logo")
            ),
            "url": safe_url(
                pick(data, "web_url", "url", "link")
            ),
        }

        old = groups[group].get(item["name"])
        if not old or (item["url"] and not old["url"]):
            groups[group][item["name"]] = item

    return {
        key: list(value.values())
        for key, value in groups.items()
        if value
    }
