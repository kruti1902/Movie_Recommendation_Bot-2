"""Additional TMDB data for FeelFlix cinematic movie pages."""

from app.services.tmdb_service import tmdb_request


TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/"


def _profile_url(path, size="w185"):
    if not path:
        return None
    return f"{TMDB_IMAGE_BASE}{size}{path}"


def get_cinematic_credits(tmdb_id):
    """Fetch detailed cast and selected crew without changing existing services."""

    if not tmdb_id:
        return None

    result = tmdb_request(f"movie/{tmdb_id}/credits")

    if not isinstance(result, dict):
        return None

    cast = []

    for person in result.get("cast", []):
        if not person.get("name"):
            continue

        cast.append({
            "name": person.get("name"),
            "character": person.get("character"),
            "profile_path": person.get("profile_path"),
            "profile_url": _profile_url(person.get("profile_path")),
            "order": person.get("order"),
        })

    crew_jobs = {
        "Director",
        "Writer",
        "Screenplay",
        "Story",
        "Producer",
        "Executive Producer",
        "Director of Photography",
        "Editor",
        "Original Music Composer",
    }

    crew = []

    for person in result.get("crew", []):
        if person.get("job") not in crew_jobs:
            continue

        if not person.get("name"):
            continue

        crew.append({
            "name": person.get("name"),
            "job": person.get("job"),
            "department": person.get("department"),
            "profile_path": person.get("profile_path"),
            "profile_url": _profile_url(person.get("profile_path")),
        })

    return {
        "cast": cast,
        "crew": crew,
        "source": "TMDB",
    }
