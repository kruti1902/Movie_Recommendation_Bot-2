
"""
FeelFlix - TMDB Dataset Ingestion

Imports approved TMDB records into PostgreSQL.
Uses TMDB ID as the unique identifier.
Preserves all existing movie records.
"""

import ast
import json
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy.dialects.postgresql import insert

from app.db import SessionLocal
from app.models import Movie

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "tmdb_movies_ready_for_import.csv"
)

BATCH_SIZE = 500


def clean_value(value):
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def parse_json_field(value):
    value = clean_value(value)

    if value is None:
        return None

    if isinstance(value, (list, dict)):
        return value

    if not isinstance(value, str):
        return value

    value = value.strip()

    if not value:
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
            if isinstance(parsed, (list, dict)):
                return parsed
        except (ValueError, SyntaxError, TypeError):
            continue

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def prepare_record(row):
    tmdb_id = clean_value(row.get("id"))
    title = clean_value(row.get("title"))

    if tmdb_id is None or title is None:
        return None

    try:
        tmdb_id = int(tmdb_id)
    except (ValueError, TypeError, OverflowError):
        return None

    record = {
        "tmdb_id": tmdb_id,
        "title": str(title).strip(),
        "original_title": clean_value(row.get("original_title")),
        "release_year": clean_value(row.get("release_year")),
        "original_language": clean_value(row.get("original_language")),
        "language": clean_value(row.get("normalized_language")),
        "overview": clean_value(row.get("overview")),
        "tagline": clean_value(row.get("tagline")),
        "genres": parse_json_field(row.get("genre_list")),
        "keywords": parse_json_field(row.get("keywords")),
        "runtime": clean_value(row.get("runtime")),
        "rating": clean_value(row.get("vote_average")),
        "vote_count": clean_value(row.get("vote_count")),
        "popularity": clean_value(row.get("popularity")),
        "poster_path": clean_value(row.get("poster_path")),
        "backdrop_path": clean_value(row.get("backdrop_path")),
        "data_source": "TMDB",
    }

    for field in ("release_year", "runtime", "vote_count"):
        value = record[field]
        if value is not None:
            try:
                record[field] = int(float(value))
            except (ValueError, TypeError, OverflowError):
                record[field] = None

    # Unknown or invalid runtime must be NULL, never zero.
    if record["runtime"] is not None and record["runtime"] <= 0:
        record["runtime"] = None

    for field in ("rating", "popularity"):
        value = record[field]
        if value is not None:
            try:
                record[field] = float(value)
            except (ValueError, TypeError, OverflowError):
                record[field] = None

    for field in (
        "title",
        "original_title",
        "original_language",
        "language",
        "overview",
        "tagline",
        "poster_path",
        "backdrop_path",
    ):
        value = record[field]
        if isinstance(value, str):
            record[field] = value.strip() or None

    model_columns = {
        column.name
        for column in Movie.__table__.columns
    }

    return {
        key: value
        for key, value in record.items()
        if key in model_columns
    }


def ingest_tmdb_movies(
    file_path=CSV_PATH,
    batch_size=BATCH_SIZE,
):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    logger.info("Reading approved TMDB dataset in chunks.")

    db = SessionLocal()

    inserted = 0
    skipped = 0
    failed = 0
    total = 0

    try:
        model_columns = {
            column.name
            for column in Movie.__table__.columns
        }

        if "tmdb_id" not in model_columns:
            raise RuntimeError(
                "Movie model does not contain tmdb_id."
            )

        reader = pd.read_csv(
            file_path,
            low_memory=False,
            chunksize=batch_size,
        )

        for chunk_number, chunk in enumerate(reader, start=1):
            total += len(chunk)
            records_by_id = {}

            for _, row in chunk.iterrows():
                try:
                    record = prepare_record(row)

                    if record is None:
                        skipped += 1
                        continue

                    records_by_id[record["tmdb_id"]] = record

                except Exception:
                    failed += 1
                    logger.exception("Failed to prepare a record.")

            if not records_by_id:
                continue

            records = list(records_by_id.values())

            try:
                statement = (
                    insert(Movie)
                    .values(records)
                    .on_conflict_do_nothing(
                        index_elements=["tmdb_id"]
                    )
                    .returning(Movie.tmdb_id)
                )

                inserted_ids = db.execute(
                    statement
                ).scalars().all()

                db.commit()

                inserted += len(inserted_ids)
                skipped += len(records) - len(inserted_ids)

            except Exception:
                db.rollback()
                failed += len(records)

                logger.exception(
                    "Database batch %s failed.",
                    chunk_number
                )

            if chunk_number % 10 == 0:
                logger.info(
                    "Processed %s records | Inserted: %s | Skipped: %s | Failed: %s",
                    total,
                    inserted,
                    skipped,
                    failed,
                )

        print("\n========== TMDB INGESTION SUMMARY ==========")
        print("Total records:", total)
        print("Inserted:", inserted)
        print("Skipped:", skipped)
        print("Failed:", failed)
        print("============================================")

        return {
            "total": total,
            "inserted": inserted,
            "skipped": skipped,
            "failed": failed,
        }

    finally:
        db.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    ingest_tmdb_movies()
