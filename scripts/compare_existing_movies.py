
import re
import json
import unicodedata
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from sqlalchemy import create_engine, text
from app.config import settings

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "datasets/processed/tmdb_movies_normalized.csv"

OUTPUT_FILE = (
    "datasets/processed/existing_movie_matches.csv"
)

REPORT_FILE = (
    "datasets/processed/movie_comparison_report.json"
)

CHUNK_SIZE = 50000


# ============================================================
# TITLE NORMALIZATION
# ============================================================

def normalize_title(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().casefold()

    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(r"[^\w\s]", " ", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


def valid_year(value):

    try:
        if pd.isna(value):
            return None

        year = int(float(value))

        if 1800 <= year <= 2035:
            return year

    except (ValueError, TypeError, OverflowError):
        pass

    return None


# ============================================================
# LOAD EXISTING DATABASE MOVIES
# ============================================================

print("\n========== CONNECTING TO DATABASE ==========")

engine = create_engine(settings.DATABASE_URL)

with engine.connect() as connection:

    existing_movies = pd.read_sql(
        text("""
            SELECT id, title, release_year
            FROM movies
            WHERE title IS NOT NULL;
        """),
        connection
    )

engine.dispose()

print("Existing database records:", len(existing_movies))


# ============================================================
# CREATE DATABASE MATCHING KEYS
# ============================================================

existing_lookup = {}

for row in existing_movies.itertuples(index=False):

    title = normalize_title(row.title)
    year = valid_year(row.release_year)

    if not title or year is None:
        continue

    key = (title, year)

    existing_lookup.setdefault(key, []).append({
        "existing_movie_id": int(row.id),
        "existing_title": row.title,
        "existing_year": year
    })

print("Unique title-year keys:", len(existing_lookup))


# ============================================================
# SCAN NEW DATASET IN CHUNKS
# ============================================================

print("\n========== COMPARING NEW DATASET ==========")

total_new_records = 0
matched_records = 0
unmatched_records = 0

matched_chunks = []

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    total_new_records += len(chunk)

    chunk_matches = []

    for row in chunk.itertuples(index=False):

        title = getattr(row, "normalized_title", None)

        if not title or pd.isna(title):
            title = normalize_title(
                getattr(row, "title", None)
            )

        year = valid_year(
            getattr(row, "release_year", None)
        )

        if not title or year is None:
            unmatched_records += 1
            continue

        key = (title, year)

        if key in existing_lookup:

            for existing in existing_lookup[key]:

                chunk_matches.append({
                    "new_tmdb_id": getattr(row, "id", None),
                    "new_imdb_id": getattr(row, "tconst", None),
                    "new_title": getattr(row, "title", None),
                    "new_original_title": getattr(
                        row, "original_title", None
                    ),
                    "new_release_year": year,
                    "existing_movie_id": existing[
                        "existing_movie_id"
                    ],
                    "existing_title": existing[
                        "existing_title"
                    ],
                    "existing_year": existing[
                        "existing_year"
                    ],
                })

        else:
            unmatched_records += 1

    matched_records += len(chunk_matches)

    if chunk_matches:
        matched_chunks.append(
            pd.DataFrame(chunk_matches)
        )

    print(
        f"Processed chunk {chunk_number} | "
        f"Total records: {total_new_records} | "
        f"Possible matches: {matched_records}"
    )


# ============================================================
# SAVE MATCH RESULTS
# ============================================================

if matched_chunks:

    matches_df = pd.concat(
        matched_chunks,
        ignore_index=True
    )

else:

    matches_df = pd.DataFrame(columns=[
        "new_tmdb_id",
        "new_imdb_id",
        "new_title",
        "new_original_title",
        "new_release_year",
        "existing_movie_id",
        "existing_title",
        "existing_year",
    ])

matches_df.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# SAVE REPORT
# ============================================================

report = {
    "existing_database_records": len(existing_movies),
    "new_dataset_records_processed": total_new_records,
    "possible_matching_pairs": matched_records,
    "unmatched_or_invalid_records": unmatched_records,
    "unique_existing_title_year_keys": len(existing_lookup),
    "matching_method": "normalized_title_and_release_year",
    "automatic_updates_performed": 0,
    "automatic_deletions_performed": 0,
}

with open(REPORT_FILE, "w") as file:
    json.dump(report, file, indent=4)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== COMPARISON COMPLETE ==========")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nSaved matching records:", OUTPUT_FILE)
print("Saved report:", REPORT_FILE)
