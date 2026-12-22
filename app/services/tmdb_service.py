
"""
FeelFlix - TMDB Service

Fetches movie details, posters, and images from TMDB.
"""

import logging
import requests

from app.config import settings


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TMDB_BASE_URL = "https://api.themoviedb.org/3"

TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/"

POSTER_SIZE = "w500"
BACKDROP_SIZE = "w1280"

REQUEST_TIMEOUT = 15


# --------------------------------------------------
# API REQUEST
# --------------------------------------------------

def tmdb_request(endpoint, params=None):
    """Send a request to the TMDB API."""

    api_key = getattr(settings, "TMDB_API_KEY", None)

    if not api_key:
        logger.warning("TMDB API key is not configured.")
        return None

    request_params = dict(params or {})
    request_params["api_key"] = api_key

    url = f"{TMDB_BASE_URL}/{endpoint.lstrip('/')}"

    try:
        response = requests.get(
            url,
            params=request_params,
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:
        logger.error("TMDB request timed out.")
        return None

    except requests.exceptions.HTTPError as error:
        logger.error("TMDB HTTP error: %s", error)
        return None

    except requests.exceptions.RequestException as error:
        logger.error("TMDB request failed: %s", error)
        return None

    except ValueError:
        logger.error("TMDB returned invalid JSON.")
        return None


# --------------------------------------------------
# IMAGE URL HELPERS
# --------------------------------------------------

def get_poster_url(poster_path, size=POSTER_SIZE):
    """Generate a complete TMDB poster URL."""

    if not poster_path:
        return None

    return f"{TMDB_IMAGE_BASE_URL}{size}{poster_path}"


def get_backdrop_url(backdrop_path, size=BACKDROP_SIZE):
    """Generate a complete TMDB backdrop URL."""

    if not backdrop_path:
        return None

    return f"{TMDB_IMAGE_BASE_URL}{size}{backdrop_path}"


# --------------------------------------------------
# SEARCH MOVIES
# --------------------------------------------------

def search_tmdb_movies(
    movie_title,
    language="en-US",
    page=1,
):
    """Search TMDB for movies using their title."""

    if not isinstance(movie_title, str) or not movie_title.strip():
        return []

    result = tmdb_request(
        "search/movie",
        params={
            "query": movie_title.strip(),
            "language": language,
            "page": page,
            "include_adult": False,
        },
    )

    if not result:
        return []

    movies = []

    for movie in result.get("results", []):

        movies.append({
            "tmdb_id": movie.get("id"),
            "title": movie.get("title"),
            "original_title": movie.get("original_title"),
            "overview": movie.get("overview"),
            "release_date": movie.get("release_date"),
            "release_year": (
                movie.get("release_date", "")[:4] or None
            ),
            "rating": movie.get("vote_average"),
            "vote_count": movie.get("vote_count"),
            "poster_path": movie.get("poster_path"),
            "poster_url": get_poster_url(
                movie.get("poster_path")
            ),
            "backdrop_path": movie.get("backdrop_path"),
            "backdrop_url": get_backdrop_url(
                movie.get("backdrop_path")
            ),
            "original_language": movie.get("original_language"),
        })

    return movies


# --------------------------------------------------
# GET MOVIE DETAILS
# --------------------------------------------------

def get_tmdb_movie_details(tmdb_id, language="en-US"):
    """Fetch detailed information for a TMDB movie."""

    if not tmdb_id:
        return None

    result = tmdb_request(
        f"movie/{tmdb_id}",
        params={
            "language": language,
        },
    )

    if not result:
        return None

    genres = [
        genre.get("name")
        for genre in result.get("genres", [])
        if genre.get("name")
    ]

    release_date = result.get("release_date")

    return {
        "tmdb_id": result.get("id"),
        "title": result.get("title"),
        "original_title": result.get("original_title"),
        "overview": result.get("overview"),
        "tagline": result.get("tagline"),
        "release_date": release_date,
        "release_year": (
            release_date[:4] if release_date else None
        ),
        "runtime": result.get("runtime"),
        "genres": genres,
        "rating": result.get("vote_average"),
        "vote_count": result.get("vote_count"),
        "popularity": result.get("popularity"),
        "original_language": result.get("original_language"),
        "poster_path": result.get("poster_path"),
        "poster_url": get_poster_url(
            result.get("poster_path")
        ),
        "backdrop_path": result.get("backdrop_path"),
        "backdrop_url": get_backdrop_url(
            result.get("backdrop_path")
        ),
        "status": result.get("status"),
        "adult": result.get("adult"),
    }


# --------------------------------------------------
# GET MOVIE CREDITS
# --------------------------------------------------

def get_tmdb_movie_credits(tmdb_id):
    """Fetch movie cast and crew."""

    if not tmdb_id:
        return None

    result = tmdb_request(
        f"movie/{tmdb_id}/credits"
    )

    if not result:
        return None

    cast = [
        member.get("name")
        for member in result.get("cast", [])[:10]
        if member.get("name")
    ]

    directors = [
        member.get("name")
        for member in result.get("crew", [])
        if member.get("job") == "Director"
    ]

    return {
        "cast": cast,
        "director": directors,
    }


# --------------------------------------------------
# GET MOVIE VIDEOS
# --------------------------------------------------

def get_tmdb_movie_videos(tmdb_id):
    """Fetch available movie trailers and videos."""

    if not tmdb_id:
        return []

    result = tmdb_request(
        f"movie/{tmdb_id}/videos"
    )

    if not result:
        return []

    videos = []

    for video in result.get("results", []):

        if (
            video.get("site") == "YouTube"
            and video.get("type") in ["Trailer", "Teaser"]
        ):
            videos.append({
                "name": video.get("name"),
                "type": video.get("type"),
                "key": video.get("key"),
                "url": (
                    f"https://www.youtube.com/watch?v="
                    f"{video.get('key')}"
                ),
            })

    return videos


# --------------------------------------------------
# COMPLETE MOVIE INFORMATION
# --------------------------------------------------

def get_complete_movie_details(tmdb_id):
    """Combine details, credits, and videos."""

    details = get_tmdb_movie_details(tmdb_id)

    if not details:
        return None

    credits = get_tmdb_movie_credits(tmdb_id) or {
        "cast": [],
        "director": [],
    }

    videos = get_tmdb_movie_videos(tmdb_id)

    details.update(credits)
    details["videos"] = videos

    return details


# --------------------------------------------------
# MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    print("\n========== FEELFLIX TMDB TEST ==========")

    if not getattr(settings, "TMDB_API_KEY", None):
        print("TMDB_API_KEY is missing from your .env file.")

    else:
        results = search_tmdb_movies("3 Idiots")

        if results:
            print("\nTMDB search successful!")

            for movie in results[:3]:
                print("\nTitle:", movie["title"])
                print("Year:", movie["release_year"])
                print("Poster:", movie["poster_url"])

        else:
            print("No results returned. Check your API key and connection.")


# --------------------------------------------------
# GET SIMILAR MOVIES
# --------------------------------------------------

def get_tmdb_similar_movies(tmdb_id, language="en-US", page=1):
    """Fetch movies TMDB identifies as similar to a movie."""

    if not tmdb_id:
        return []

    result = tmdb_request(
        f"movie/{tmdb_id}/similar",
        params={
            "language": language,
            "page": page,
        },
    )

    if not result:
        return []

    movies = []

    for movie in result.get("results", []):
        release_date = movie.get("release_date")

        movies.append({
            "tmdb_id": movie.get("id"),
            "title": movie.get("title"),
            "original_title": movie.get("original_title"),
            "overview": movie.get("overview"),
            "release_date": release_date,
            "release_year": release_date[:4] if release_date else None,
            "rating": movie.get("vote_average"),
            "vote_count": movie.get("vote_count"),
            "poster_path": movie.get("poster_path"),
            "poster_url": get_poster_url(movie.get("poster_path")),
        })

    return movies


# --------------------------------------------------
# GET REGION-SPECIFIC WATCH PROVIDERS
# --------------------------------------------------

def get_tmdb_watch_providers(tmdb_id, region="IN"):
    """Fetch streaming provider availability for a country.

    Results are country-specific and reflect TMDB's latest response.
    They should not be treated as guaranteed real-time availability.
    """

    if not tmdb_id:
        return None

    if not isinstance(region, str) or len(region.strip()) != 2:
        raise ValueError("Region must be a two-letter country code.")

    region = region.strip().upper()

    result = tmdb_request(
        f"movie/{tmdb_id}/watch/providers"
    )

    if not result:
        return None

    country_data = result.get("results", {}).get(region)

    if not isinstance(country_data, dict):
        return None

    provider_groups = {}

    for category in ("flatrate", "rent", "buy", "free", "ads"):
        provider_groups[category] = [
            {
                "provider_id": provider.get("provider_id"),
                "provider_name": provider.get("provider_name"),
                "logo_path": provider.get("logo_path"),
                "display_priority": provider.get("display_priority"),
            }
            for provider in country_data.get(category, [])
            if provider.get("provider_name")
        ]

    return {
        "region": region,
        "link": country_data.get("link"),
        "providers": provider_groups,
        "source": "TMDB",
    }
