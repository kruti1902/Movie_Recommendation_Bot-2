
"""
FeelFlix - Emotion Tagging

Generates validated emotional metadata using Gemini.
Preserves existing metadata and processes movies in safe batches.
Includes persistent checkpoints, retry handling and review tracking.
"""

import json
import logging
import os
import re

from pathlib import Path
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

BATCH_LIMIT = 10
REQUEST_DELAY_SECONDS = 1

TABLE_NAME = "movies"

CHECKPOINT_FILE = (
    Path(__file__).resolve().parent
    / "emotion_tagging_checkpoint.json"
)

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
# CHECKPOINT HELPERS
# --------------------------------------------------

def get_checkpoint_source_key(source_name=None):
    """Return an independent checkpoint key for each source."""

    return source_name or "__all_sources__"


def load_emotion_checkpoint(source_name=None):
    """Load progress and review IDs for the selected source."""

    if not CHECKPOINT_FILE.exists():
        return {
            "last_processed_id": 0,
            "review_ids": [],
        }

    try:
        with open(CHECKPOINT_FILE, "r") as file:
            data = json.load(file)

        source_key = get_checkpoint_source_key(source_name)

        sources = data.get("sources", {})

        checkpoint = sources.get(source_key, {})

        return {
            "last_processed_id": int(
                checkpoint.get("last_processed_id", 0)
            ),
            "review_ids": checkpoint.get("review_ids", []),
        }

    except (
        ValueError,
        TypeError,
        json.JSONDecodeError,
        OSError,
        AttributeError,
    ):
        logger.warning(
            "Could not read checkpoint. Starting from ID 0."
        )

        return {
            "last_processed_id": 0,
            "review_ids": [],
        }


def save_emotion_checkpoint(
    movie_id,
    review_ids,
    source_name=None,
):
    """Persist progress without overwriting other source checkpoints."""

    source_key = get_checkpoint_source_key(source_name)

    data = {"sources": {}}

    if CHECKPOINT_FILE.exists():
        try:
            with open(CHECKPOINT_FILE, "r") as file:
                existing_data = json.load(file)

            if isinstance(existing_data, dict):
                data = existing_data

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError,
            OSError,
        ):
            logger.warning(
                "Existing checkpoint is invalid. Creating a new one."
            )

    if "sources" not in data or not isinstance(data["sources"], dict):
        data["sources"] = {}

    data["sources"][source_key] = {
        "last_processed_id": int(movie_id),
        "review_ids": sorted(set(review_ids)),
    }

    temporary_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with open(temporary_file, "w") as file:
        json.dump(
            data,
            file,
            indent=4,
        )

    os.replace(temporary_file, CHECKPOINT_FILE)


# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def get_value(movie, field, default=None):
    """Read a value from a dictionary or movie object."""

    if isinstance(movie, dict):
        return movie.get(field, default)

    return getattr(movie, field, default)


def is_missing(value):
    """
    Identify genuinely missing metadata.

    None means missing.
    An empty list means evaluated with no applicable values.
    """

    if value is None:
        return True

    # Empty lists are valid evaluated metadata.
    if isinstance(value, list):
        return False

    if isinstance(value, (tuple, dict)):
        return len(value) == 0

    if isinstance(value, str):
        return value.strip().lower() in {
            "",
            "null",
            "none",
            "unknown",
        }

    return False


# --------------------------------------------------
# PARSE GEMINI JSON
# --------------------------------------------------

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
            raise ValueError(
                "Invalid Gemini JSON response."
            )

        return json.loads(match.group())


# --------------------------------------------------
# NORMALIZE LISTS
# --------------------------------------------------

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
17. Return every field shown in the JSON schema.
18. Use [] when a list has been evaluated and no applicable values exist.
"""


# --------------------------------------------------
# VALIDATE EMOTION DATA
# --------------------------------------------------

def validate_emotion_data(data):
    """Validate Gemini output before database updates."""

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    required_list_fields = [
        "primary_emotions",
        "secondary_emotions",
        "emotional_experiences",
        "mood_tags",
        "themes",
    ]

    for field in required_list_fields:

        if field not in data:
            raise ValueError(
                f"Gemini response missing required field: {field}"
            )

        if not isinstance(data[field], list):
            raise ValueError(
                f"Invalid list field returned by Gemini: {field}"
            )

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

    mood_tags = normalize_list(
        data.get("mood_tags")
    )

    themes = normalize_list(
        data.get("themes")
    )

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

def prepare_metadata_update(
    movie,
    emotion_data,
    movies_table,
):
    """
    Update only missing fields.

    Existing populated metadata is never overwritten.
    Empty lists are accepted as evaluated metadata.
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

        if field in LIST_FIELDS:
            if not isinstance(new_value, list):
                continue

        if field == "ending_type":
            if new_value == "unknown":
                continue

        if field == "emotional_tone":
            if new_value == "unknown":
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
    """
    Select movies missing all three core emotional fields.

    This is the initial tagging pass.
    Partially tagged movies require a separate enrichment pass.
    """

    emotional_fields = [
        "primary_emotions",
        "secondary_emotions",
        "emotional_experiences",
    ]

    conditions = []

    for field in emotional_fields:

        if field not in movies_table.columns:
            continue

        conditions.append(
            f"""
            (
                {field} IS NULL
                OR TRIM({field}::text) IN (
                    '',
                    'null',
                    'none'
                )
            )
            """
        )

    if not conditions:
        raise RuntimeError(
            "No emotional classification columns found."
        )

    return text(
        "(" + " AND ".join(conditions) + ")"
    )


# --------------------------------------------------
# SOURCE INFORMATION CONDITION
# --------------------------------------------------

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
                f"""
                NULLIF(
                    TRIM(COALESCE({field}::text, '')),
                    ''
                ) IS NOT NULL
                """
            )

    if not conditions:
        raise RuntimeError(
            "No movie description columns found."
        )

    return text(
        "(" + " OR ".join(conditions) + ")"
    )


# --------------------------------------------------
# PROCESS MOVIES
# --------------------------------------------------

def process_emotion_tagging(
    limit=BATCH_LIMIT,
    source_name=None,
    after_id=0,
):
    """Process a safe batch with persistent retry handling."""

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(
            "limit must be a positive integer."
        )

    if not isinstance(after_id, int) or after_id < 0:
        raise ValueError(
            "after_id must be a non-negative integer."
        )

    checkpoint = load_emotion_checkpoint(source_name)

    # Resume automatically unless a manual cursor is supplied.
    if after_id == 0:
        after_id = checkpoint["last_processed_id"]

    last_id = after_id

    review_ids = list(
        checkpoint.get("review_ids", [])
    )

    movies_table = get_movies_table()

    missing_condition = get_missing_metadata_condition(
        movies_table
    )

    source_condition = get_source_information_condition(
        movies_table
    )

    if source_name:

        if "data_source" not in movies_table.columns:
            raise RuntimeError(
                "The movies table does not contain data_source."
            )

        source_condition = (
            source_condition
            & (
                movies_table.c.data_source == source_name
            )
        )

    processed = 0
    partially_tagged = 0
    failed = 0
    skipped = 0

    quota_exhausted = False
    stopped_on_failure = False

    # --------------------------------------------------
    # SELECT BATCH
    # --------------------------------------------------

    with engine.connect() as connection:

        query = (
            select(movies_table)
            .where(missing_condition)
            .where(source_condition)
            .where(movies_table.c.id > after_id)
            .order_by(movies_table.c.id)
            .limit(limit)
        )

        movies = connection.execute(
            query
        ).mappings().all()

    logger.info(
        "Movies selected for tagging: %s",
        len(movies),
    )

    if source_name:
        logger.info(
            "Source filter: %s",
            source_name,
        )

    logger.info(
        "Starting after movie ID: %s",
        after_id,
    )

    # --------------------------------------------------
    # PROCESS EACH MOVIE
    # --------------------------------------------------

    for index, row in enumerate(movies):

        movie = SimpleNamespace(**dict(row))

        try:

            logger.info(
                "Tagging movie %s: %s",
                index + 1,
                movie.title,
            )

            emotion_data = tag_movie_emotions(movie)

            # ------------------------------------------
            # CHECK EMOTIONAL EVIDENCE
            # ------------------------------------------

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

                # Save for manual review.
                review_ids.append(movie.id)

                # Deliberate skip: do not repeatedly block
                # future batches on this movie.
                last_id = movie.id

                save_emotion_checkpoint(
                    last_id,
                    review_ids,
                    source_name,
                )

                continue

            # ------------------------------------------
            # PREPARE DATABASE UPDATE
            # ------------------------------------------

            updates = prepare_metadata_update(
                movie,
                emotion_data,
                movies_table,
            )

            if not updates:

                skipped += 1

                logger.warning(
                    "No new metadata available: %s",
                    movie.title,
                )

                review_ids.append(movie.id)

                last_id = movie.id

                save_emotion_checkpoint(
                    last_id,
                    review_ids,
                    source_name,
                )

                continue

            # ------------------------------------------
            # COMMIT DATABASE UPDATE
            # ------------------------------------------

            with engine.begin() as connection:

                connection.execute(
                    update(movies_table)
                    .where(
                        movies_table.c.id == movie.id
                    )
                    .values(**updates)
                )

            # ------------------------------------------
            # CHECK REMAINING MISSING METADATA
            # ------------------------------------------

            final_metadata = {
                field: updates.get(
                    field,
                    get_value(movie, field)
                )
                for field in METADATA_FIELDS
                if field in movies_table.columns
            }

            remaining_fields = [
                field
                for field, value in final_metadata.items()
                if is_missing(value)
            ]

            # ------------------------------------------
            # UPDATE CHECKPOINT AFTER COMMIT
            # ------------------------------------------

            processed += 1

            last_id = movie.id

            if remaining_fields:

                partially_tagged += 1

                logger.info(
                    "Remaining unavailable metadata for %s: %s",
                    movie.title,
                    remaining_fields,
                )

            save_emotion_checkpoint(
                last_id,
                review_ids,
                source_name,
            )

            logger.info(
                "Successfully tagged: %s | Fields updated: %s",
                movie.title,
                len(updates),
            )

        except Exception as error:

            failed += 1
            stopped_on_failure = True

            error_message = str(error)

            if "GEMINI_QUOTA_EXHAUSTED" in error_message:

                quota_exhausted = True

                logger.error(
                    "Gemini quota exhausted. Stopping batch."
                )

            logger.exception(
                "Failed to tag movie ID %s: %s",
                movie.id,
                movie.title,
            )

            logger.warning(
                "Checkpoint remains at ID %s. "
                "Movie ID %s will be retried.",
                last_id,
                movie.id,
            )

            # Stop immediately. Never pass a failed movie.
            break

        finally:

            if (
                index < len(movies) - 1
                and not stopped_on_failure
            ):
                sleep(REQUEST_DELAY_SECONDS)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== EMOTION TAGGING SUMMARY ==========")

    print("Selected movies:", len(movies))
    print("Successfully tagged:", processed)
    print("Partially tagged:", partially_tagged)
    print("Skipped for review:", skipped)
    print("Failed:", failed)
    print("Last processed movie ID:", last_id)
    print("Movies requiring review:", len(set(review_ids)))

    if quota_exhausted:

        print(
            "Status: STOPPED - Gemini quota exhausted"
        )

    elif stopped_on_failure:

        print(
            "Status: STOPPED - Failed movie will be retried"
        )

    else:

        print(
            "Status: BATCH COMPLETED"
        )

    print("==============================================")

    return {
        "selected": len(movies),
        "processed": processed,
        "partially_tagged": partially_tagged,
        "skipped": skipped,
        "failed": failed,
        "quota_exhausted": quota_exhausted,
        "last_id": last_id,
        "review_ids": sorted(set(review_ids)),
    }


# --------------------------------------------------


# --------------------------------------------------
# ENDING METADATA ENRICHMENT
# --------------------------------------------------

def process_ending_enrichment(limit=10):
    """Enrich only missing ending metadata."""

    checkpoint_file = Path(__file__).resolve().parent / (
        "ending_enrichment_checkpoint.json"
    )

    checkpoint = {"last_processed_id": 0}

    if checkpoint_file.exists():
        try:
            with open(checkpoint_file, "r") as file:
                checkpoint = json.load(file)
        except (ValueError, OSError):
            logger.warning("Starting a fresh ending checkpoint.")

    last_id = int(checkpoint.get("last_processed_id", 0))
    movies_table = get_movies_table()

    required_fields = {
        "id", "title", "ending_type", "is_happy_ending"
    }
    missing_fields = required_fields - set(movies_table.columns.keys())

    if missing_fields:
        raise RuntimeError(
            f"Missing database columns: {sorted(missing_fields)}"
        )

    missing_ending = text("""
        (
            ending_type IS NULL
            OR LOWER(TRIM(ending_type::text))
                IN ('', 'unknown', 'null', 'none')
            OR is_happy_ending IS NULL
        )
    """)

    source_condition = get_source_information_condition(movies_table)

    with engine.connect() as connection:
        movies = connection.execute(
            select(movies_table)
            .where(missing_ending)
            .where(source_condition)
            .where(movies_table.c.id > last_id)
            .order_by(movies_table.c.id)
            .limit(limit)
        ).mappings().all()

    print("Movies selected:", len(movies))

    processed = 0
    failed = 0

    for movie_row in movies:
        movie = SimpleNamespace(**dict(movie_row))

        try:
            print(f"Checking ending: {movie.title}")
            emotion_data = tag_movie_emotions(movie)

            updates = {}
            current_ending = get_value(movie, "ending_type")
            current_happy = get_value(movie, "is_happy_ending")

            if is_missing(current_ending):
                ending = emotion_data.get("ending_type")
                if ending in ALLOWED_ENDINGS and ending != "unknown":
                    updates["ending_type"] = ending

            if current_happy is None:
                happy = emotion_data.get("is_happy_ending")
                if isinstance(happy, bool):
                    updates["is_happy_ending"] = happy

            if updates:
                with engine.begin() as connection:
                    connection.execute(
                        update(movies_table)
                        .where(movies_table.c.id == movie.id)
                        .values(**updates)
                    )
                print("Updated:", updates)
            else:
                print("No reliable ending evidence:", movie.title)

            last_id = movie.id
            processed += 1

            checkpoint_file.write_text(
                json.dumps({"last_processed_id": last_id}, indent=4)
            )

        except Exception:
            failed += 1
            logger.exception(
                "Ending enrichment failed for %s", movie.title
            )
            break

        finally:
            sleep(REQUEST_DELAY_SECONDS)

    print("\nENDING ENRICHMENT SUMMARY")
    print("Selected:", len(movies))
    print("Processed:", processed)
    print("Failed:", failed)
    print("Last processed ID:", last_id)

# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    process_emotion_tagging(
        limit=BATCH_LIMIT
    )
