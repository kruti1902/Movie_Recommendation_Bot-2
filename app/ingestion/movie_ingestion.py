
"""
FeelFlix - Movie Ingestion

Loads cleaned movie records from CSV and inserts them
into PostgreSQL using the existing Movie model.
"""

import ast
import json
import logging
from pathlib import Path

import pandas as pd

from app.db import get_db
from app.models import Movie


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MERGED_DATA_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "merged_movies.csv"
)

BATCH_SIZE = 500


# CSV column name -> Movie model field name
# Only fields available in the existing Movie model are mapped.

COLUMN_MAPPING = {
    "title": "title",
    "original_title": "original_title",
    "release_year": "release_year",
    "language": "language",
    "overview": "overview",
    "tagline": "tagline",
    "genres": "genres",
    "keywords": "keywords",
    "runtime": "runtime",
    "rating": "rating",
    "vote_count": "vote_count",
    "popularity": "popularity",
    "poster_path": "poster_path",
    "backdrop_path": "backdrop_path",
    "source_dataset": "data_source",
}


LIST_FIELDS = {
    "genres",
    "keywords",
    "secondary_emotions",
    "emotional_experiences",
    "mood_tags",
    "themes",
    "streaming_providers",
}


def load_merged_movies(file_path=MERGED_DATA_PATH):
    """Load the merged CSV dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Merged dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    logger.info(
        "Loaded merged dataset | Total movies: %s",
        len(df)
    )

    return df


def clean_value(value):
    """Convert Pandas missing values into Python None."""

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def parse_list_value(value):
    """Convert CSV list-like strings into Python lists."""

    value = clean_value(value)

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        return [value]

    if not isinstance(value, str):
        return [value]

    value = value.strip()

    if not value:
        return []

    try:
        parsed = json.loads(value)

        if isinstance(parsed, list):
            return parsed

        if isinstance(parsed, dict):
            return [parsed]

    except (json.JSONDecodeError, TypeError):
        pass

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return parsed

        if isinstance(parsed, dict):
            return [parsed]

    except (ValueError, SyntaxError):
        pass

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def prepare_movie_record(row, model_columns):
    """Convert one CSV row into a Movie model dictionary."""

    record = {}

    for csv_column, model_field in COLUMN_MAPPING.items():

        if csv_column not in row.index:
            continue

        if model_field not in model_columns:
            continue

        value = clean_value(row[csv_column])

        if value is None:
            continue

        if model_field in LIST_FIELDS:

            value = parse_list_value(value)

        elif model_field in {
            "release_year",
            "runtime",
            "vote_count",
        }:

            try:
                value = int(float(value))

            except (ValueError, TypeError, OverflowError):
                value = None

            if model_field == "runtime" and value is not None and value <= 0:
                value = None

        elif model_field in {
            "rating",
            "popularity",
        }:

            try:
                value = float(value)

            except (ValueError, TypeError, OverflowError):
                value = None

        elif isinstance(value, str):

            value = value.strip()

        if value is not None:
            record[model_field] = value

    return record


def get_existing_movie_keys(db, model_columns):
    """Collect existing movie identifiers from PostgreSQL."""

    required_fields = [
        "title",
        "release_year",
    ]

    if not all(
        field in model_columns
        for field in required_fields
    ):

        raise RuntimeError(
            "Movie model must contain title and release_year fields."
        )

    query_fields = [
        Movie.title,
        Movie.release_year,
    ]

    has_tmdb_id = "tmdb_id" in model_columns

    if has_tmdb_id:
        query_fields.append(Movie.tmdb_id)

    existing_rows = db.query(*query_fields).all()

    existing_title_years = set()
    existing_tmdb_ids = set()

    for item in existing_rows:

        title = item[0]
        year = item[1]

        if title:

            normalized_title = str(title).strip().lower()

            if year is not None:

                existing_title_years.add(
                    (normalized_title, int(year))
                )

        if has_tmdb_id:

            tmdb_id = item[2]

            if tmdb_id is not None:

                existing_tmdb_ids.add(int(tmdb_id))

    return existing_title_years, existing_tmdb_ids


def commit_movie_batch(
    db,
    batch,
    inserted_count,
    failed_count
):
    """Commit a batch and update insertion counters."""

    if not batch:
        return inserted_count, failed_count

    batch_size = len(batch)

    try:

        db.add_all(batch)
        db.commit()

        inserted_count += batch_size

        logger.info(
            "Inserted movies: %s",
            inserted_count
        )

    except Exception:

        db.rollback()

        failed_count += batch_size

        logger.exception(
            "Failed to insert batch of %s movies.",
            batch_size
        )

    finally:

        batch.clear()

    return inserted_count, failed_count


def ingest_movies(file_path=MERGED_DATA_PATH):
    """Insert cleaned movies into PostgreSQL."""

    logger.info(
        "========== FEELFLIX MOVIE INGESTION =========="
    )

    df = load_merged_movies(file_path)

    model_columns = {
        column.name
        for column in Movie.__table__.columns
    }

    db_generator = get_db()
    db = next(db_generator)

    inserted_count = 0
    skipped_count = 0
    failed_count = 0

    batch = []

    pending_title_years = set()
    pending_tmdb_ids = set()

    try:

        existing_title_years, existing_tmdb_ids = (
            get_existing_movie_keys(
                db,
                model_columns
            )
        )

        logger.info(
            "Existing database movie records: %s",
            len(existing_title_years)
        )

        for _, row in df.iterrows():

            try:

                record = prepare_movie_record(
                    row,
                    model_columns
                )

                title = record.get("title")

                if not title:

                    skipped_count += 1
                    continue

                # CORRECTED: Use release_year, not year.
                year = record.get("release_year")

                tmdb_id = record.get("tmdb_id")

                normalized_title = (
                    title.strip().lower()
                )

                title_year_key = None

                if year is not None:

                    title_year_key = (
                        normalized_title,
                        int(year)
                    )

                # Check existing TMDB IDs.
                if (
                    tmdb_id is not None
                    and int(tmdb_id) in existing_tmdb_ids
                ):

                    skipped_count += 1
                    continue

                # Check existing title and release year.
                if (
                    title_year_key is not None
                    and (
                        title_year_key in existing_title_years
                        or title_year_key in pending_title_years
                    )
                ):

                    skipped_count += 1
                    continue

                # Check pending TMDB IDs.
                if (
                    tmdb_id is not None
                    and int(tmdb_id) in pending_tmdb_ids
                ):

                    skipped_count += 1
                    continue

                batch.append(
                    Movie(**record)
                )

                if title_year_key is not None:
                    pending_title_years.add(
                        title_year_key
                    )

                if tmdb_id is not None:
                    pending_tmdb_ids.add(
                        int(tmdb_id)
                    )

                # Insert records in batches.
                if len(batch) >= BATCH_SIZE:

                    batch_size = len(batch)

                    inserted_before = inserted_count
                    failed_before = failed_count

                    inserted_count, failed_count = (
                        commit_movie_batch(
                            db,
                            batch,
                            inserted_count,
                            failed_count
                        )
                    )

                    if inserted_count > inserted_before:

                        existing_title_years.update(
                            pending_title_years
                        )

                        existing_tmdb_ids.update(
                            pending_tmdb_ids
                        )

                    pending_title_years.clear()
                    pending_tmdb_ids.clear()

            except Exception:

                failed_count += 1

                logger.exception(
                    "Failed to prepare movie: %s",
                    row.get("title", "Unknown")
                )

        # Insert remaining records.
        if batch:

            inserted_before = inserted_count

            inserted_count, failed_count = (
                commit_movie_batch(
                    db,
                    batch,
                    inserted_count,
                    failed_count
                )
            )

            if inserted_count > inserted_before:

                existing_title_years.update(
                    pending_title_years
                )

                existing_tmdb_ids.update(
                    pending_tmdb_ids
                )

            pending_title_years.clear()
            pending_tmdb_ids.clear()

        logger.info(
            "Movie ingestion completed."
        )

    except Exception:

        db.rollback()

        logger.exception(
            "Movie ingestion failed."
        )

        raise

    finally:

        db.close()

        try:
            db_generator.close()

        except Exception:
            pass

    print("\n========== INGESTION SUMMARY ==========")

    print(
        "Total CSV records:",
        len(df)
    )

    print(
        "Successfully inserted:",
        inserted_count
    )

    print(
        "Skipped records:",
        skipped_count
    )

    print(
        "Failed records:",
        failed_count
    )

    print("=======================================")

    return {
        "total_records": len(df),
        "inserted": inserted_count,
        "skipped": skipped_count,
        "failed": failed_count,
    }


if __name__ == "__main__":

    ingest_movies()
