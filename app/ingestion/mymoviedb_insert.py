
"""
FeelFlix - Safe MyMovieDB Insertion

Inserts genuinely new MyMovieDB records into PostgreSQL.

Safety:
- Dry-run is the default.
- Actual insertion requires --execute.
- Existing title + year records are never overwritten.
- Different release years are treated as separate movies.
- Duplicate source records are skipped.
- Existing embeddings and emotional metadata are preserved.
"""

import argparse
import ast
import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Movie


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "mymoviedb_dry_run_report.csv"
)

BATCH_SIZE = 100

MAX_TITLE_LENGTH = 255


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def clean_value(value):
    """Convert missing Pandas values to None."""

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def normalize_title(title):
    """Normalize titles for exact matching."""

    if title is None:
        return ""

    return " ".join(
        str(title).strip().lower().split()
    )


def normalize_year(year):
    """Convert a valid release year into an integer."""

    year = clean_value(year)

    if year is None:
        return None

    try:
        numeric_year = float(year)

        if not numeric_year.is_integer():
            return None

        year = int(numeric_year)

        if year < 1800 or year > 2100:
            return None

        return year

    except (ValueError, TypeError, OverflowError):
        return None


# --------------------------------------------------
# LIST FIELD PARSING
# --------------------------------------------------

def parse_list_value(value):
    """Convert comma-separated or JSON values into lists."""

    value = clean_value(value)

    if value is None:
        return None

    if isinstance(value, list):
        return value or None

    if isinstance(value, dict):
        return [value]

    if not isinstance(value, str):
        return [value]

    value = value.strip()

    if not value:
        return None

    try:
        parsed = json.loads(value)

        if isinstance(parsed, list):
            return parsed or None

        if isinstance(parsed, dict):
            return [parsed]

    except (json.JSONDecodeError, TypeError):
        pass

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return parsed or None

        if isinstance(parsed, dict):
            return [parsed]

    except (ValueError, SyntaxError):
        pass

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ] or None


# --------------------------------------------------
# NUMERIC CONVERSION
# --------------------------------------------------

def convert_integer(value):
    value = clean_value(value)

    if value is None:
        return None

    try:
        number = float(value)

        if not number.is_integer():
            return None

        return int(number)

    except (ValueError, TypeError, OverflowError):
        return None


def convert_float(value):
    value = clean_value(value)

    if value is None:
        return None

    try:
        return float(value)

    except (ValueError, TypeError, OverflowError):
        return None


# --------------------------------------------------
# LOAD SOURCE REPORT
# --------------------------------------------------

def load_candidates():
    """Load candidates identified by the dry-run report."""

    if not REPORT_FILE.exists():
        raise FileNotFoundError(
            f"Dry-run report not found: {REPORT_FILE}"
        )

    df = pd.read_csv(
        REPORT_FILE,
        encoding="utf-8"
    )

    if "integration_status" not in df.columns:
        raise ValueError(
            "integration_status column is missing."
        )

    candidates = df[
        df["integration_status"] == "new_candidate"
    ].copy()

    logger.info(
        "Candidates from previous dry run: %s",
        len(candidates)
    )

    return candidates


# --------------------------------------------------
# READ EXISTING DATABASE KEYS
# --------------------------------------------------

def get_existing_keys(session):
    """Read existing title and release-year combinations."""

    query = select(
        Movie.title,
        Movie.release_year
    )

    rows = session.execute(query).all()

    existing_keys = set()

    for title, year in rows:

        normalized_title = normalize_title(title)
        normalized_year = normalize_year(year)

        if normalized_title and normalized_year is not None:
            existing_keys.add(
                (normalized_title, normalized_year)
            )

    return existing_keys


# --------------------------------------------------
# PREPARE MOVIE RECORD
# --------------------------------------------------

def prepare_movie_record(row):
    """Map source columns to existing Movie model fields."""

    title = clean_value(row.get("title"))
    year = normalize_year(row.get("release_year"))

    if title is None or not str(title).strip():
        raise ValueError("Missing movie title.")

    title = str(title).strip()

    if len(title) > MAX_TITLE_LENGTH:
        raise ValueError(
            f"Title exceeds {MAX_TITLE_LENGTH} characters: {title}"
        )

    if year is None:
        raise ValueError(
            f"Missing or invalid release year: {title}"
        )

    record = {
        "title": title,
        "release_year": year,
    }

    # Text fields
    text_fields = [
        "original_title",
        "language",
        "original_language",
        "overview",
        "tagline",
        "poster_path",
        "backdrop_path",
    ]

    for field in text_fields:

        value = clean_value(row.get(field))

        if value is None:
            continue

        value = str(value).strip()

        if not value:
            continue

        # Respect database VARCHAR limits.
        limits = {
            "original_title": 255,
            "language": 100,
            "original_language": 50,
            "tagline": 500,
            "poster_path": 500,
            "backdrop_path": 500,
        }

        if field in limits and len(value) > limits[field]:
            logger.warning(
                "Omitting oversized optional field %s for %s",
                field,
                title
            )
            continue

        record[field] = value

    # JSON list fields
    for field in ["genres", "keywords"]:

        value = parse_list_value(row.get(field))

        if value:
            record[field] = value

    # Integer fields
    for field in ["runtime", "vote_count"]:

        value = convert_integer(row.get(field))

        if value is not None:
            if field == "runtime" and value > 0:
                record[field] = value
            elif field == "vote_count" and value >= 0:
                record[field] = value

    # Floating-point fields
    for field in ["rating", "popularity"]:

        value = convert_float(row.get(field))

        if value is not None and value >= 0:
            record[field] = value

    # Preserve the source identity.
    record["data_source"] = "mymoviedb"

    # Deliberately do not set:
    # tmdb_id
    # embedding
    # primary_emotions
    # secondary_emotions
    # emotional_experiences
    # mood_tags
    # emotional_intensity
    # emotional_tone
    # themes
    # ending_type
    # is_happy_ending
    #
    # These remain NULL/default for later processing.

    return record


# --------------------------------------------------
# VALIDATE CANDIDATES
# --------------------------------------------------

def validate_candidates(candidates, existing_keys):
    """
    Recheck every candidate against the live database.

    Different years remain separate records.
    """

    source_keys = []

    for _, row in candidates.iterrows():

        title = normalize_title(row.get("title"))
        year = normalize_year(row.get("release_year"))

        if title and year is not None:
            source_keys.append((title, year))

    source_counts = Counter(source_keys)

    seen_source_keys = set()

    valid_records = []

    skipped_existing = 0
    skipped_duplicate = 0
    skipped_invalid = 0

    for _, row in candidates.iterrows():

        try:
            record = prepare_movie_record(row)

            key = (
                normalize_title(record["title"]),
                record["release_year"],
            )

            # Skip source duplicates.
            if source_counts[key] > 1:
                skipped_duplicate += 1
                continue

            if key in seen_source_keys:
                skipped_duplicate += 1
                continue

            seen_source_keys.add(key)

            # Recheck the current database.
            if key in existing_keys:
                skipped_existing += 1
                continue

            valid_records.append(record)

        except (ValueError, TypeError) as error:

            skipped_invalid += 1

            logger.warning(
                "Skipping invalid record: %s",
                error
            )

    return {
        "records": valid_records,
        "skipped_existing": skipped_existing,
        "skipped_duplicate": skipped_duplicate,
        "skipped_invalid": skipped_invalid,
    }


# --------------------------------------------------
# PRINT SUMMARY
# --------------------------------------------------

def print_summary(result, execute=False):

    print("\n========== MYMOVIEDB INSERTION SUMMARY ==========")

    print(
        "Ready to insert:",
        len(result["records"])
    )

    print(
        "Skipped - already existing:",
        result["skipped_existing"]
    )

    print(
        "Skipped - duplicate source:",
        result["skipped_duplicate"]
    )

    print(
        "Skipped - invalid:",
        result["skipped_invalid"]
    )

    if execute:
        print("Mode: ACTUAL INSERTION")
    else:
        print("Mode: DRY RUN - DATABASE UNCHANGED")

    print("=================================================")


# --------------------------------------------------
# INSERT IN BATCHES
# --------------------------------------------------

def insert_movie_records(session, records):
    """Insert validated new records in safe batches."""

    inserted = 0
    failed = 0

    for start in range(0, len(records), BATCH_SIZE):

        batch_records = records[
            start:start + BATCH_SIZE
        ]

        try:
            objects = [
                Movie(**record)
                for record in batch_records
            ]

            session.add_all(objects)
            session.commit()

            inserted += len(objects)

            logger.info(
                "Inserted %s / %s movies",
                inserted,
                len(records)
            )

        except Exception:

            session.rollback()

            failed += len(batch_records)

            logger.exception(
                "Insertion batch failed at position %s",
                start
            )

    return {
        "inserted": inserted,
        "failed": failed,
    }


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_integration(execute=False):
    """Run dry-run or actual insertion."""

    logger.info(
        "========== FEELFLIX MYMOVIEDB INTEGRATION =========="
    )

    candidates = load_candidates()

    with Session(engine) as session:

        existing_keys = get_existing_keys(session)

        logger.info(
            "Existing title-year combinations: %s",
            len(existing_keys)
        )

        result = validate_candidates(
            candidates,
            existing_keys
        )

        print_summary(
            result,
            execute=execute
        )

        if not execute:
            logger.info(
                "Dry run complete. No database changes made."
            )

            return result

        confirmation = input(
            "\nType INSERT to confirm database insertion: "
        )

        if confirmation != "INSERT":
            print("Insertion cancelled. Database unchanged.")
            return result

        insertion_result = insert_movie_records(
            session,
            result["records"]
        )

        print("\n========== FINAL INSERTION RESULT ==========")

        print(
            "Successfully inserted:",
            insertion_result["inserted"]
        )

        print(
            "Failed:",
            insertion_result["failed"]
        )

        print("============================================")

        return {
            **result,
            **insertion_result,
        }


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Safe MyMovieDB integration for FeelFlix."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Enable actual database insertion."
    )

    args = parser.parse_args()

    run_integration(
        execute=args.execute
    )
