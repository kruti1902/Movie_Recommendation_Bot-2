
"""
FeelFlix - Emotion Tagging

Uses Gemini to assign emotional tags and experiences to movies.
Uses SQLAlchemy table reflection instead of importing a missing Movie model.
"""

import json
import logging
import re

from types import SimpleNamespace

from sqlalchemy import (
    MetaData,
    Table,
    select,
    update,
    text,
)

from app.db import engine
from app.llm import generate_response
from app.emotion.emotion_taxonomy import get_primary_emotions


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

BATCH_LIMIT = 10

TABLE_NAME = "movies"

SUPPORTED_EXPERIENCES = [
    "feel_good",
    "cute_romance",
    "intense_romance",
    "heartbreaking_romance",
    "bittersweet",
    "tearjerker",
    "comforting",
    "healing",
    "escapist",
    "motivational",
    "nostalgic",
    "revenge_driven",
    "psychological_thriller",
    "mind_bending",
    "dark_comedy",
    "adventure",
    "inspirational",
]

ALLOWED_ENDINGS = {
    "happy",
    "sad",
    "bittersweet",
    "open",
    "hopeful",
    "tragic",
    "unknown",
}

METADATA_FIELDS = [
    "primary_emotions",
    "secondary_emotions",
    "emotional_experiences",
    "mood_tags",
    "emotional_intensity",
    "emotional_tone",
    "themes",
    "ending_type",
    "is_happy_ending",
]


# --------------------------------------------------
# DATABASE TABLE
# --------------------------------------------------

def get_movies_table():
    """Reflect the existing PostgreSQL movies table."""

    metadata = MetaData()

    movies = Table(
        TABLE_NAME,
        metadata,
        autoload_with=engine,
    )

    required_columns = {
        "id",
        "title",
        "primary_emotions",
        "emotional_experiences",
    }

    missing = required_columns - set(movies.columns.keys())

    if missing:
        raise RuntimeError(
            "Missing required movies table columns: "
            + ", ".join(sorted(missing))
        )

    return movies


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def get_value(movie, field, default=None):
    """Safely read a movie field."""

    if isinstance(movie, dict):
        return movie.get(field, default)

    return getattr(movie, field, default)


def is_missing(value):
    """Check whether a metadata value is empty."""

    if value is None:
        return True

    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0

    if isinstance(value, str):
        return value.strip().lower() in {
            "",
            "[]",
            "{}",
            "null",
            "none",
            "unknown",
        }

    return False


def parse_gemini_json(response):
    """Extract JSON from Gemini's response."""

    if not response:
        raise ValueError("Empty Gemini response.")

    response = response.strip()

    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response,
        flags=re.IGNORECASE,
    ).strip()

    try:
        return json.loads(response)

    except json.JSONDecodeError:
        match = re.search(
            r"\{.*\}",
            response,
            re.DOTALL,
        )

        if not match:
            raise ValueError(
                "Gemini did not return valid JSON."
            )

        return json.loads(match.group())


# --------------------------------------------------
# BUILD GEMINI PROMPT
# --------------------------------------------------

def build_emotion_prompt(movie):
    """Create an emotion-analysis prompt from movie metadata."""

    primary_emotions = get_primary_emotions()

    title = get_value(movie, "title", "Unknown")
    year = get_value(movie, "release_year", "Unknown")
    overview = (
        get_value(movie, "overview")
        or get_value(movie, "storyline")
        or "Not available"
    )

    genres = get_value(movie, "genres") or []
    tagline = get_value(movie, "tagline") or "Not available"

    return f"""
You are an expert movie emotion analyst.

Analyze the movie using the information provided.

MOVIE INFORMATION:

Title: {title}
Year: {year}
Overview: {overview}
Genres: {genres}
Tagline: {tagline}

SUPPORTED PRIMARY EMOTIONS:
{primary_emotions}

SUPPORTED EMOTIONAL EXPERIENCES:
{SUPPORTED_EXPERIENCES}

INTENSITY SCALE:
1 = Very mild
2 = Mild
3 = Moderate
4 = Strong
5 = Very intense

Return ONLY valid JSON:

{{
    "primary_emotions": ["love"],
    "secondary_emotions": ["happiness", "excitement"],
    "emotional_experiences": ["cute_romance", "feel_good"],
    "mood_tags": ["romantic", "uplifting"],
    "emotional_intensity": 3,
    "emotional_tone": "warm",
    "themes": ["love", "relationships"],
    "ending_type": "unknown",
    "is_happy_ending": null
}}

RULES:

1. Use only supported primary emotions.
2. Use only supported emotional experiences.
3. Do not invent movie details.
4. Base tags on the available overview, storyline, genres and tagline.
5. Do not assume every romance movie is happy.
6. Do not assume every sad movie has a tragic ending.
7. Do not infer an ending from the title or genre.
8. If information is insufficient, use empty lists.
9. Do not label a movie as a tearjerker without evidence.
10. Do not label a movie as inspirational without evidence.
11. Emotional intensity must be between 1 and 5.
12. ending_type must be one of:
    happy, sad, bittersweet, open, hopeful, tragic, unknown.
13. If the ending is unknown, return null for is_happy_ending.
14. Return JSON only.
"""


# --------------------------------------------------
# VALIDATE EMOTION DATA
# --------------------------------------------------

def validate_emotion_data(data):
    """Validate and normalize Gemini's emotional output."""

    if not isinstance(data, dict):
        raise ValueError(
            "Emotion response must be a JSON object."
        )

    valid_emotions = set(get_primary_emotions())

    def clean_list(values, allowed=None):
        if not isinstance(values, list):
            return []

        cleaned = []

        for value in values:
            if not isinstance(value, str):
                continue

            value = (
                value.strip()
                .lower()
                .replace(" ", "_")
            )

            if value and (
                allowed is None or value in allowed
            ):
                if value not in cleaned:
                    cleaned.append(value)

        return cleaned

    primary = clean_list(
        data.get("primary_emotions"),
        valid_emotions,
    )

    secondary = clean_list(
        data.get("secondary_emotions"),
        valid_emotions,
    )

    experiences = clean_list(
        data.get("emotional_experiences"),
        set(SUPPORTED_EXPERIENCES),
    )

    mood_tags = clean_list(data.get("mood_tags"))
    themes = clean_list(data.get("themes"))

    try:
        intensity = int(data.get("emotional_intensity", 3))
    except (TypeError, ValueError):
        intensity = 3

    intensity = max(1, min(5, intensity))

    ending = data.get("ending_type", "unknown")

    if not isinstance(ending, str):
        ending = "unknown"

    ending = ending.strip().lower()

    if ending not in ALLOWED_ENDINGS:
        ending = "unknown"

    happy_ending = data.get("is_happy_ending")

    if not isinstance(happy_ending, bool):
        happy_ending = None

    tone = data.get("emotional_tone", "unknown")

    if not isinstance(tone, str):
        tone = "unknown"

    return {
        "primary_emotions": primary,
        "secondary_emotions": secondary,
        "emotional_experiences": experiences,
        "mood_tags": mood_tags,
        "emotional_intensity": intensity,
        "emotional_tone": tone.strip().lower(),
        "themes": themes,
        "ending_type": ending,
        "is_happy_ending": happy_ending,
    }


# --------------------------------------------------
# TAG ONE MOVIE
# --------------------------------------------------

def tag_movie_emotions(movie):
    """Generate emotional metadata for one movie."""

    prompt = build_emotion_prompt(movie)

    response = generate_response(prompt)

    raw_data = parse_gemini_json(response)

    return validate_emotion_data(raw_data)


# --------------------------------------------------
# PREPARE SAFE DATABASE UPDATE
# --------------------------------------------------

def prepare_metadata_update(movie, emotion_data, movies_table):
    """
    Update only missing metadata fields.

    Existing populated values are never overwritten.
    """

    updates = {}

    for field in METADATA_FIELDS:

        if field not in movies_table.columns:
            continue

        existing_value = get_value(movie, field)

        if is_missing(existing_value):
            new_value = emotion_data.get(field)

            if new_value is not None:
                updates[field] = new_value

    return updates


# --------------------------------------------------
# DATABASE PROCESSING
# --------------------------------------------------

def process_emotion_tagging(limit=BATCH_LIMIT):
    """Process a configurable batch of existing movies."""

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(
            "limit must be a positive integer."
        )

    movies_table = get_movies_table()

    processed = 0
    failed = 0
    skipped = 0
    quota_exhausted = False

    # Select rows with missing emotional metadata.
    missing_condition = text(
        """
        (
            primary_emotions IS NULL
            OR primary_emotions::text IN ('', '[]', '{}', 'null')
            OR emotional_experiences IS NULL
            OR emotional_experiences::text IN ('', '[]', '{}', 'null')
        )
        """
    )

    with engine.connect() as connection:
        movies = connection.execute(
            select(movies_table)
            .where(missing_condition)
            .order_by(movies_table.c.id)
            .limit(limit)
        ).mappings().all()

    logger.info(
        "Movies selected for tagging: %s",
        len(movies),
    )

    for row in movies:

        movie = SimpleNamespace(**dict(row))

        try:
            logger.info(
                "Tagging movie: %s",
                movie.title,
            )

            emotion_data = tag_movie_emotions(movie)

            updates = prepare_metadata_update(
                movie,
                emotion_data,
                movies_table,
            )

            if not updates:
                skipped += 1
                continue

            # Commit each movie independently.
            with engine.begin() as connection:
                connection.execute(
                    update(movies_table)
                    .where(
                        movies_table.c.id == movie.id
                    )
                    .values(**updates)
                )

            processed += 1

            logger.info(
                "Successfully tagged: %s",
                movie.title,
            )

        except Exception as error:

            failed += 1

            error_message = str(error)

            if "GEMINI_QUOTA_EXHAUSTED" in error_message:
                quota_exhausted = True

                logger.error(
                    "Gemini quota exhausted. "
                    "Stopping processing."
                )

                break

            logger.exception(
                "Failed to tag movie: %s",
                movie.title,
            )

    print("\n========== EMOTION TAGGING SUMMARY ==========")
    print("Selected movies:", len(movies))
    print("Successfully tagged:", processed)
    print("Skipped:", skipped)
    print("Failed:", failed)

    if quota_exhausted:
        print("Status: STOPPED - Gemini quota exhausted")

    print("==============================================")

    return {
        "selected": len(movies),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "quota_exhausted": quota_exhausted,
    }


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    process_emotion_tagging(limit=BATCH_LIMIT)
