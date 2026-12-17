
"""
FeelFlix - Deterministic Response Service

Generates personalized movie recommendation explanations
using verified database records. No LLM/API required.
"""

import logging


logger = logging.getLogger(__name__)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def safe_list(value):
    """Convert strings or collections into readable lists."""

    if value is None:
        return []

    if isinstance(value, str):
        return [
            item.strip()
            for item in value.replace("|", ",").split(",")
            if item.strip()
        ]

    if isinstance(value, (list, tuple, set)):
        return [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]

    return []


def clean_movie_data(movie):
    """Prepare verified movie information."""

    if not isinstance(movie, dict):
        return {}

    fields = (
        "title",
        "release_year",
        "language",
        "overview",
        "storyline",
        "tagline",
        "emotional_tone",
        "emotional_intensity",
        "ending_type",
        "is_happy_ending",
        "runtime",
        "rating",
    )

    cleaned = {
        field: movie.get(field)
        for field in fields
    }

    list_fields = (
        "genres",
        "keywords",
        "emotional_experiences",
        "primary_emotions",
        "secondary_emotions",
        "mood_tags",
        "themes",
    )

    for field in list_fields:
        cleaned[field] = safe_list(movie.get(field))

    return cleaned


# --------------------------------------------------
# LEGACY PROMPT HELPER
# --------------------------------------------------

def build_response_prompt(
    user_query,
    parsed_query,
    recommendations,
):
    """
    Retained for backward compatibility.

    This function no longer creates an LLM prompt.
    It returns a readable representation of verified data.
    """

    records = [
        clean_movie_data(movie)
        for movie in recommendations
        if isinstance(movie, dict)
    ]

    return (
        "User request: "
        + str(user_query)
        + "\nPreferences: "
        + str(parsed_query or {})
        + "\nVerified movie records: "
        + str(records)
    )


# --------------------------------------------------
# PREFERENCE EXTRACTION
# --------------------------------------------------

def _get_preferences(parsed_query):
    """Extract requested experiences and emotions."""

    if not isinstance(parsed_query, dict):
        return [], []

    experiences = (
        parsed_query.get("desired_experiences")
        or parsed_query.get("desired_experience")
        or []
    )

    emotions = (
        parsed_query.get("desired_emotions")
        or parsed_query.get("target_emotion")
        or []
    )

    if isinstance(experiences, str):
        experiences = [experiences]

    if isinstance(emotions, str):
        emotions = [emotions]

    return safe_list(experiences), safe_list(emotions)


# --------------------------------------------------
# MOVIE EXPLANATION
# --------------------------------------------------

def _explain_movie(movie, experiences, emotions):
    """Build an explanation using only verified movie metadata."""

    title = movie.get("title") or "Unknown title"
    year = movie.get("release_year")

    heading = f"**{title}**"

    if year:
        heading += f" ({year})"

    lines = [heading]

    storyline = (
        movie.get("storyline")
        or movie.get("overview")
    )

    if storyline:
        lines.append(str(storyline))

    genres = safe_list(movie.get("genres"))

    if genres:
        lines.append(
            "**Genres:** " + ", ".join(genres)
        )

    movie_experiences = safe_list(
        movie.get("emotional_experiences")
    )

    movie_emotions = (
        safe_list(movie.get("primary_emotions"))
        + safe_list(movie.get("secondary_emotions"))
        + safe_list(movie.get("mood_tags"))
    )

    experience_matches = [
        item for item in experiences
        if item.lower() in {
            tag.lower() for tag in movie_experiences
        }
    ]

    emotion_matches = [
        item for item in emotions
        if item.lower() in {
            tag.lower() for tag in movie_emotions
        }
    ]

    if experience_matches:
        lines.append(
            "**Why it matches:** Its recorded emotional "
            "experiences include "
            + ", ".join(experience_matches)
            + "."
        )

    elif emotion_matches:
        lines.append(
            "**Why it matches:** Its recorded emotion tags include "
            + ", ".join(emotion_matches)
            + "."
        )

    elif movie_experiences:
        lines.append(
            "**Recorded experiences:** "
            + ", ".join(movie_experiences)
        )

    if movie.get("rating") is not None:
        lines.append(
            f"**Rating:** {movie['rating']}"
        )

    if movie.get("language"):
        lines.append(
            f"**Language:** {movie['language']}"
        )

    return "\n".join(lines)


# --------------------------------------------------
# FALLBACK / PRIMARY RESPONSE
# --------------------------------------------------

def generate_fallback_response(recommendations):
    """Generate a factual response from database records."""

    if not recommendations:
        return (
            "I couldn't find suitable movies in the database "
            "for this request. Try changing your preferences "
            "or describing another movie experience."
        )

    lines = [
        "Here are some movies matching your request:"
    ]

    for movie in recommendations:
        if not isinstance(movie, dict):
            continue

        title = movie.get("title") or "Unknown title"
        year = movie.get("release_year")

        if year:
            title += f" ({year})"

        lines.append(f"- **{title}**")

    lines.append(
        "\nWould you like to explore more movies?"
    )

    return "\n".join(lines)


def generate_recommendation_response(
    user_query,
    parsed_query=None,
    recommendations=None,
):
    """
    Generate a deterministic recommendation explanation.

    No Gemini or external LLM calls are made.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    if not isinstance(recommendations, list):
        recommendations = []

    recommendations = [
        clean_movie_data(movie)
        for movie in recommendations
        if isinstance(movie, dict)
    ]

    if not recommendations:
        return generate_fallback_response([])

    experiences, emotions = _get_preferences(parsed_query)

    lines = [
        "Based on your preferences, here are some movies "
        "retrieved from the FeelFlix database:"
    ]

    for movie in recommendations:
        lines.append("")
        lines.append(
            _explain_movie(movie, experiences, emotions)
        )

    lines.append("")
    lines.append(
        "Would you like more recommendations or details "
        "about any of these movies?"
    )

    return "\n".join(lines)


# --------------------------------------------------
# FORMAT RECOMMENDATION RESPONSE
# --------------------------------------------------

def format_recommendation_response(
    recommendations,
    explanation,
):
    """Combine movie records and their explanation."""

    if not isinstance(recommendations, list):
        recommendations = []

    recommendations = [
        movie
        for movie in recommendations
        if isinstance(movie, dict)
    ]

    if not isinstance(explanation, str):
        explanation = ""

    return {
        "success": bool(recommendations),
        "explanation": explanation,
        "total_recommendations": len(recommendations),
        "recommendations": recommendations,
    }


# --------------------------------------------------
# LOCAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    sample_movies = [
        {
            "title": "Example Movie",
            "release_year": 2020,
            "language": "Hindi",
            "overview": "A story about love and relationships.",
            "genres": ["Romance", "Comedy"],
            "emotional_experiences": ["comforting"],
            "primary_emotions": ["love", "happiness"],
            "rating": 7.8,
        }
    ]

    sample_preferences = {
        "current_mood": "sadness",
        "desired_experiences": ["comforting"],
    }

    print(
        generate_recommendation_response(
            user_query="I feel sad and want a comforting movie.",
            parsed_query=sample_preferences,
            recommendations=sample_movies,
        )
    )
