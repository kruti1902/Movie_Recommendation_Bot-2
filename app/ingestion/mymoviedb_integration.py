
"""
FeelFlix - MyMovieDB Integration (Dry Run)

Compares the cleaned MyMovieDB dataset with existing PostgreSQL
movie records without modifying the database.

Matching strategy:
1. Normalized movie title + release year.
2. Detect duplicate records inside the source dataset.
3. Detect ambiguous matches inside the existing database.
4. Separate records requiring manual review.

No database INSERT, UPDATE, or DELETE operations are performed.
"""

import logging
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sqlalchemy import select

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

SOURCE_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "mymoviedb_cleaned.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

REPORT_FILE = (
    REPORT_DIR
    / "mymoviedb_dry_run_report.csv"
)


# --------------------------------------------------
# NORMALIZATION HELPERS
# --------------------------------------------------

def normalize_title(title):
    """Normalize a movie title for comparison."""

    if title is None:
        return ""

    title = str(title).strip().lower()

    title = re.sub(r"\s+", " ", title)

    return title


def normalize_year(year):
    """Convert a release year into an integer safely."""

    if year is None:
        return None

    try:
        if pd.isna(year):
            return None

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
# LOAD SOURCE DATASET
# --------------------------------------------------

def load_source_dataset():
    """Load the cleaned MyMovieDB dataset."""

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"MyMovieDB dataset not found: {SOURCE_FILE}"
        )

    logger.info("Loading source dataset: %s", SOURCE_FILE)

    df = pd.read_csv(
        SOURCE_FILE,
        engine="python",
        on_bad_lines="warn",
        encoding="utf-8",
    )

    required_columns = {
        "title",
        "release_year",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    logger.info(
        "Source records loaded: %s",
        len(df)
    )

    return df


# --------------------------------------------------
# LOAD EXISTING DATABASE RECORDS
# --------------------------------------------------

def load_existing_movies():
    """
    Read existing movie identifiers from PostgreSQL.

    This function performs SELECT only.
    """

    logger.info("Reading existing PostgreSQL movie records...")

    query = select(
        Movie.id,
        Movie.title,
        Movie.release_year,
    )

    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    existing_movies = []

    for row in rows:

        existing_movies.append({
            "id": row["id"],
            "title": row["title"],
            "release_year": normalize_year(
                row["release_year"]
            ),
        })

    logger.info(
        "Existing database records: %s",
        len(existing_movies)
    )

    return existing_movies


# --------------------------------------------------
# BUILD DATABASE MATCH INDEX
# --------------------------------------------------

def build_existing_movie_index(existing_movies):
    """
    Build an index using normalized title and release year.

    Multiple records with the same key are retained so that
    ambiguous database matches can be identified.
    """

    index = defaultdict(list)

    for movie in existing_movies:

        title = normalize_title(movie["title"])
        year = movie["release_year"]

        if not title or year is None:
            continue

        key = (title, year)

        index[key].append(movie)

    return index


# --------------------------------------------------
# DETECT SOURCE DUPLICATES
# --------------------------------------------------

def find_source_duplicates(df):
    """Find repeated title-year combinations in the source."""

    counts = defaultdict(int)

    for _, row in df.iterrows():

        title = normalize_title(row["title"])
        year = normalize_year(row["release_year"])

        if not title or year is None:
            continue

        counts[(title, year)] += 1

    return {
        key
        for key, count in counts.items()
        if count > 1
    }


# --------------------------------------------------
# CLASSIFY SOURCE RECORDS
# --------------------------------------------------

def classify_source_records(df, existing_index):
    """
    Classify every source record without changing the database.

    Possible statuses:
    - matched_existing
    - new_candidate
    - duplicate_in_source
    - ambiguous_database_match
    - missing_title
    - missing_release_year
    """

    duplicate_keys = find_source_duplicates(df)

    results = []

    for source_index, row in df.iterrows():

        title = row.get("title")
        year = normalize_year(row.get("release_year"))

        normalized_title = normalize_title(title)

        result = row.to_dict()

        result["source_row"] = int(source_index) + 1
        result["normalized_title"] = normalized_title
        result["normalized_year"] = year
        result["existing_movie_id"] = None
        result["match_count"] = 0

        # Missing title
        if not normalized_title:

            result["integration_status"] = "missing_title"

            results.append(result)
            continue

        # Missing or invalid release year
        if year is None:

            result["integration_status"] = (
                "missing_release_year"
            )

            results.append(result)
            continue

        key = (normalized_title, year)

        # Duplicate source records
        if key in duplicate_keys:

            result["integration_status"] = (
                "duplicate_in_source"
            )

            result["match_count"] = sum(
                1
                for _, source_row in df.iterrows()
                if (
                    normalize_title(source_row.get("title")),
                    normalize_year(source_row.get("release_year"))
                ) == key
            )

            results.append(result)
            continue

        # Find existing database matches
        matches = existing_index.get(key, [])

        result["match_count"] = len(matches)

        if len(matches) > 1:

            result["integration_status"] = (
                "ambiguous_database_match"
            )

        elif len(matches) == 1:

            result["integration_status"] = (
                "matched_existing"
            )

            result["existing_movie_id"] = matches[0]["id"]

        else:

            result["integration_status"] = (
                "new_candidate"
            )

        results.append(result)

    return pd.DataFrame(results)


# --------------------------------------------------
# PRINT DRY-RUN SUMMARY
# --------------------------------------------------

def print_dry_run_summary(report, existing_movies):
    """Print classification results."""

    status_counts = (
        report["integration_status"]
        .value_counts()
        .to_dict()
    )

    print("\n========== FEELFLIX MYMOVIEDB DRY RUN ==========")

    print(
        "Source records:",
        len(report)
    )

    print(
        "Existing database records:",
        len(existing_movies)
    )

    print("\nClassification:")

    statuses = [
        "matched_existing",
        "new_candidate",
        "duplicate_in_source",
        "ambiguous_database_match",
        "missing_title",
        "missing_release_year",
    ]

    for status in statuses:

        print(
            f"{status}:",
            status_counts.get(status, 0)
        )

    print("\nPotential new movies:")

    new_movies = report[
        report["integration_status"] == "new_candidate"
    ]

    print(
        "New candidates:",
        len(new_movies)
    )

    if not new_movies.empty:

        columns = [
            "title",
            "release_year",
            "language",
            "rating",
        ]

        available_columns = [
            column
            for column in columns
            if column in new_movies.columns
        ]

        print(
            new_movies[available_columns].head(10).to_string(
                index=False
            )
        )

    print("\nRecords requiring manual review:")

    review_statuses = [
        "duplicate_in_source",
        "ambiguous_database_match",
        "missing_title",
        "missing_release_year",
    ]

    review_records = report[
        report["integration_status"].isin(review_statuses)
    ]

    print(
        "Records requiring review:",
        len(review_records)
    )

    print("\n===============================================")


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

def save_dry_run_report(report):
    """Save classification results to a separate CSV."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        REPORT_FILE,
        index=False,
        encoding="utf-8",
    )

    logger.info(
        "Dry-run report saved: %s",
        REPORT_FILE
    )


# --------------------------------------------------
# MAIN DRY-RUN PIPELINE
# --------------------------------------------------

def run_mymoviedb_dry_run():
    """Run the complete read-only integration comparison."""

    logger.info(
        "========== MYMOVIEDB INTEGRATION DRY RUN =========="
    )

    source_df = load_source_dataset()

    existing_movies = load_existing_movies()

    existing_index = build_existing_movie_index(
        existing_movies
    )

    report = classify_source_records(
        source_df,
        existing_index
    )

    print_dry_run_summary(
        report,
        existing_movies
    )

    save_dry_run_report(report)

    logger.info(
        "Dry run completed. Database was not modified."
    )

    return report


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    run_mymoviedb_dry_run()
