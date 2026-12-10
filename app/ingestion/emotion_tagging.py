
"""
FeelFlix - Emotion Tagging

Generates validated emotional metadata using Gemini.
Preserves existing metadata and processes movies in safe batches.
"""

import json
import logging
import re

from time import sleep
from types import SimpleNamespace

from sqlalchemy import MetaData, Table, select, update, text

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

BATCH_LIMIT = 5
REQUEST_DELAY_SECONDS = 1

TABLE_NAME = "movies"

SUPPORTED_EXPERIENCES = {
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
    "inspirational",
    "nostalgic",
    "revenge_driven",
    "psychological_thriller",
    "mind_bending",
    "dark_comedy",
    "adventure",
    "suspenseful",
    "mysterious",
    "empowering",
    "wholesome",
    "tragic",
    "playful",
    "emotionally_intense",
    "relaxing",
    "peaceful",
}

ALLOWED_ENDINGS = {
    "happy",
    "sad",
    "bittersweet",
    "open",
    "hopeful",
    "tragic",
    "unknown",
}

LIST_FIELDS = {
    "primary_emotions",
    "secondary_emotions",
    "emotional_experiences",
    "mood_tags",
    "themes",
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

    required_columns = {"id", "title"}

    missing = required_columns - set(movies.columns.keys())

    if missing:
        raise RuntimeError(
            "Missing required columns: "
            + ", ".join(sorted(missing))
        )

    return movies


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def get_value(movie, field, default=None):
    if isinstance(movie, dict):
        return movie.get(field, default)

    return getattr(movie, field, default)


def is_missing(value):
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
    """Extract JSON from Gemini response."""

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
            raise ValueError("Invalid Gemini JSON response.")

        return json.loads(match.group())


def normalize_list(values, allowed=None):
    """Clean a list and optionally enforce allowed values."""

    if not isinstance(values, list):
        return []

    cleaned = []

    for value in values:
        if not isinstance(value, str):
            continue

        value = value.strip().lower().replace(" ", "_")

        if not value:
            continue

        if allowed is not None and value not in allowed:
            continue

        if value not in cleaned:
            cleaned.append(value)

    return cleaned


# --------------------------------------------------
# BUILD GEMINI PROMPT
# --------------------------------------------------

def build_emotion_prompt(movie):
    """Build an evidence-based emotional analysis prompt."""

    title = get_value(movie, "title", "Unknown")
    year = get_value(movie, "release_year", "Unknown")

    overview = (
        get_value(movie, "overview")
        or get_value(movie, "storyline")
        or "Not available"
    )

    genres = get_value(movie, "genres") or []
    tagline = get_value(movie, "tagline") or "Not available"

    primary_emotions = get_primary_emotions()

    return f"""
You are a professional movie metadata analyst.

Analyze this movie using ONLY the information supplied.

MOVIE:
Title: {title}
Year: {year}
Overview: {overview}
Genres: {genres}
Tagline: {tagline}

ALLOWED PRIMARY EMOTIONS:
{primary_emotions}

ALLOWED EMOTIONAL EXPERIENCES:
{sorted(SUPPORTED_EXPERIENCES)}

INTENSITY:
1 = Very mild
2 = Mild
3 = Moderate
4 = Strong
5 = Very intense

Return ONLY valid JSON in this format:

{{
    "primary_emotions": [],
    "secondary_emotions": [],
    "emotional_experiences": [],
    "mood_tags": [],
    "emotional_intensity": null,
    "emotional_tone": "unknown",
    "themes": [],
    "ending_type": "unknown",
    "is_happy_ending": null
}}

STRICT RULES:

1. Use only allowed primary emotions.
2. Use only allowed emotional experiences.
3. Do not invent movie information.
4. Use the overview, storyline, genres and tagline as evidence.
5. Genre alone is not sufficient evidence for a specific emotional experience.
6. Do not assume romance means cute_romance or feel_good.
7. Do not assume drama means tearjerker.
8. Do not assume thriller means psychological_thriller.
9. Do not assume a movie has a happy ending.
10. Never guess an ending from the title or genre.
11. If evidence is insufficient, return empty lists.
12. If emotional intensity cannot be reasonably estimated, return null.
13. Intensity must be an integer from 1 to 5 or null.
14. If the ending is unknown, use ending_type "unknown"
    and is_happy_ending null.
15. is_happy_ending must be true, false or null.
16. Do not include explanations outside JSON.
"""


# --------------------------------------------------
# VALIDATE EMOTION DATA
# --------------------------------------------------

def validate_emotion_data(data):
    """Validate Gemini output before database updates."""

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    valid_emotions = {
        str(value).strip().lower()
        for value in get_primary_emotions()
    }

    primary = normalize_list(
        data.get("primary_emotions"),
        valid_emotions,
    )

    secondary = normalize_list(
        data.get("secondary_emotions"),
        valid_emotions,
    )

    experiences = normalize_list(
        data.get("emotional_experiences"),
        SUPPORTED_EXPERIENCES,
    )

    mood_tags = normalize_list(data.get("mood_tags"))
    themes = normalize_list(data.get("themes"))

    raw_intensity = data.get("emotional_intensity")

    intensity = None

    if raw_intensity is not None:
        try:
            numeric_intensity = float(raw_intensity)

            if (
                numeric_intensity.is_integer()
                and 1 <= numeric_intensity <= 5
            ):
                intensity = int(numeric_intensity)

        except (TypeError, ValueError):
            intensity = None

    ending = data.get("ending_type", "unknown")

    if not isinstance(ending, str):
        ending = "unknown"

    ending = ending.strip().lower()

    if ending not in ALLOWED_ENDINGS:
        ending = "unknown"

    happy_ending = data.get("is_happy_ending")

    if not isinstance(happy_ending, bool):
        happy_ending = None

    # Do not accept a happy-ending claim without
    # an explicitly identified ending.
    if ending == "unknown":
        happy_ending = None

    tone = data.get("emotional_tone", "unknown")

    if not isinstance(tone, str):
        tone = "unknown"

    tone = tone.strip().lower()

    if not tone:
        tone = "unknown"

    return {
        "primary_emotions": primary,
        "secondary_emotions": secondary,
        "emotional_experiences": experiences,
        "mood_tags": mood_tags,
        "emotional_intensity": intensity,
        "emotional_tone": tone,
        "themes": themes,
        "ending_type": ending,
        "is_happy_ending": happy_ending,
    }


# --------------------------------------------------
# TAG ONE MOVIE
# --------------------------------------------------

def tag_movie_emotions(movie):
    """Generate and validate metadata for one movie."""

    prompt = build_emotion_prompt(movie)

    response = generate_response(prompt)

    raw_data = parse_gemini_json(response)

    return validate_emotion_data(raw_data)


# --------------------------------------------------
# PREPARE SAFE DATABASE UPDATE
# --------------------------------------------------

def prepare_metadata_update(movie, emotion_data, movies_table):
    """
    Update only missing fields with meaningful values.

    Existing populated metadata is never overwritten.
    """

    updates = {}

    for field in METADATA_FIELDS:

        if field not in movies_table.columns:
            continue

        existing_value = get_value(movie, field)

        if not is_missing(existing_value):
            continue

        new_value = emotion_data.get(field)

        if new_value is None:
            continue

        # Do not save empty lists as successful tags.
        if field in LIST_FIELDS and not new_value:
            continue

        # Do not save unknown or unsupported endings.
        if field == "ending_type" and new_value == "unknown":
            continue

        if field == "emotional_tone" and new_value == "unknown":
            continue

        if field == "emotional_intensity":
            if not isinstance(new_value, int):
                continue

            if not 1 <= new_value <= 5:
                continue

        if field == "is_happy_ending":
            if not isinstance(new_value, bool):
                continue

        updates[field] = new_value

    return updates


# --------------------------------------------------
# FIND INCOMPLETE MOVIES
# --------------------------------------------------

def get_missing_metadata_condition(movies_table):
    """Build a condition using available metadata columns."""

    conditions = []

    for field in METADATA_FIELDS:

        if field not in movies_table.columns:
            continue

        if field in LIST_FIELDS:
            conditions.append(
                f"""
                (
                    {field} IS NULL
                    OR {field}::text IN ('', '[]', '{{}}', 'null')
                )
                """
            )

        elif field == "emotional_intensity":
            conditions.append(
                f"{field} IS NULL"
            )

        elif field == "is_happy_ending":
            conditions.append(
                f"{field} IS NULL"
            )

        else:
            conditions.append(
                f"""
                (
                    {field} IS NULL
                    OR LOWER(TRIM({field}::text))
                       IN ('', 'unknown', 'null')
                )
                """
            )

    if not conditions:
        raise RuntimeError("No emotional metadata columns found.")

    return text("(" + " OR ".join(conditions) + ")")


def get_source_information_condition(movies_table):
    """Avoid selecting movies with no descriptive information."""

    source_fields = [
        "overview",
        "storyline",
        "tagline",
    ]

    conditions = []

    for field in source_fields:
        if field in movies_table.columns:
            conditions.append(
                f"NULLIF(TRIM(COALESCE({field}::text, '')), '') IS NOT NULL"
            )

    if not conditions:
        raise RuntimeError(
            "No movie description columns found."
        )

    return text("(" + " OR ".join(conditions) + ")")


# --------------------------------------------------
# PROCESS MOVIES
# --------------------------------------------------

def process_emotion_tagging(limit=BATCH_LIMIT):
    """Process a safe batch of movies."""

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer.")

    movies_table = get_movies_table()

    missing_condition = get_missing_metadata_condition(
        movies_table
    )

    source_condition = get_source_information_condition(
        movies_table
    )

    processed = 0
    partially_tagged = 0
    failed = 0
    skipped = 0
    quota_exhausted = False

    with engine.connect() as connection:

        movies = connection.execute(
            select(movies_table)
            .where(missing_condition)
            .where(source_condition)
            .order_by(movies_table.c.id)
            .limit(limit)
        ).mappings().all()

    logger.info(
        "Movies selected for tagging: %s",
        len(movies),
    )

    for index, row in enumerate(movies):

        movie = SimpleNamespace(**dict(row))

        try:
            logger.info(
                "Tagging movie %s: %s",
                index + 1,
                movie.title,
            )

            emotion_data = tag_movie_emotions(movie)

            # A movie must receive at least one meaningful
            # emotional label to count as successfully tagged.
            has_emotional_labels = bool(
                emotion_data["primary_emotions"]
                or emotion_data["secondary_emotions"]
                or emotion_data["emotional_experiences"]
            )

            if not has_emotional_labels:
                skipped += 1

                logger.warning(
                    "Insufficient emotional evidence: %s",
                    movie.title,
                )

                continue

            updates = prepare_metadata_update(
                movie,
                emotion_data,
                movies_table,
            )

            if not updates:
                skipped += 1
                continue

            with engine.begin() as connection:
                connection.execute(
                    update(movies_table)
                    .where(
                        movies_table.c.id == movie.id
                    )
                    .values(**updates)
                )

            processed += 1

            if len(updates) < len(METADATA_FIELDS):
                partially_tagged += 1

            logger.info(
                "Successfully tagged: %s | Fields updated: %s",
                movie.title,
                len(updates),
            )

            if index < len(movies) - 1:
                sleep(REQUEST_DELAY_SECONDS)

        except Exception as error:

            failed += 1

            error_message = str(error)

            if "GEMINI_QUOTA_EXHAUSTED" in error_message:
                quota_exhausted = True

                logger.error(
                    "Gemini quota exhausted. Stopping batch."
                )

                break

            logger.exception(
                "Failed to tag movie: %s",
                movie.title,
            )

    print("\n========== EMOTION TAGGING SUMMARY ==========")
    print("Selected movies:", len(movies))
    print("Successfully tagged:", processed)
    print("Partially tagged:", partially_tagged)
    print("Skipped:", skipped)
    print("Failed:", failed)

    if quota_exhausted:
        print("Status: STOPPED - Gemini quota exhausted")
    else:
        print("Status: BATCH COMPLETED")

    print("==============================================")

    return {
        "selected": len(movies),
        "processed": processed,
        "partially_tagged": partially_tagged,
        "skipped": skipped,
        "failed": failed,
        "quota_exhausted": quota_exhausted,
    }


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    process_emotion_tagging(limit=BATCH_LIMIT)
