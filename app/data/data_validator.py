
"""
FeelFlix - Data Validator

Validates the cleaned and merged movie dataset
before inserting movies into PostgreSQL.
"""

import logging
from pathlib import Path

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MERGED_DATA_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "merged_movies.csv"
)

REQUIRED_COLUMNS = [
    "title",
    "release_year",
    "language",
    "overview",
    "genres",
    "source_dataset",
]

EXPECTED_COLUMNS = [
    "title",
    "original_title",
    "release_date",
    "release_year",
    "language",
    "overview",
    "tagline",
    "genres",
    "keywords",
    "runtime",
    "rating",
    "vote_count",
    "popularity",
    "budget",
    "revenue",
    "cast",
    "director",
    "production_companies",
    "poster_path",
    "backdrop_path",
    "source_dataset",
]


def load_merged_dataset(file_path=MERGED_DATA_PATH):
    """Load the merged movie dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Merged dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    logger.info(
        "Loaded merged dataset | Rows: %s | Columns: %s",
        len(df),
        len(df.columns)
    )

    return df


def validate_columns(df):
    """Check required and expected columns."""

    missing_required = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    missing_expected = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_required:
        logger.error(
            "Missing required columns: %s",
            missing_required
        )
    else:
        logger.info("All required columns are present.")

    if missing_expected:
        logger.warning(
            "Missing expected columns: %s",
            missing_expected
        )
    else:
        logger.info("All expected columns are present.")

    return {
        "missing_required": missing_required,
        "missing_expected": missing_expected,
    }


def validate_titles(df):
    """Check missing and empty movie titles."""

    if "title" not in df.columns:
        return {"missing_titles": None, "empty_titles": None}

    missing_titles = int(df["title"].isna().sum())

    empty_titles = int(
        df["title"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    logger.info("Missing titles: %s", missing_titles)
    logger.info("Empty titles: %s", empty_titles)

    return {
        "missing_titles": missing_titles,
        "empty_titles": empty_titles,
    }


def validate_release_years(df):
    """Check release-year values."""

    if "release_year" not in df.columns:
        return {}

    years = pd.to_numeric(
        df["release_year"],
        errors="coerce"
    )

    current_year = pd.Timestamp.now().year

    missing_years = int(years.isna().sum())

    invalid_years = int(
        ((years < 1880) | (years > current_year + 2))
        .fillna(False)
        .sum()
    )

    logger.info("Missing release years: %s", missing_years)
    logger.info("Invalid release years: %s", invalid_years)

    return {
        "missing_release_years": missing_years,
        "invalid_release_years": invalid_years,
    }


def validate_numeric_fields(df):
    """Check invalid numeric values."""

    results = {}

    numeric_columns = [
        "runtime",
        "rating",
        "vote_count",
        "popularity",
        "budget",
        "revenue",
    ]

    for column in numeric_columns:

        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid = int(
            (
                values.notna()
                & ~values.map(lambda value: value >= 0)
            ).sum()
        )

        results[column] = invalid

        logger.info(
            "%s | Invalid negative values: %s",
            column,
            invalid
        )

    if "rating" in df.columns:

        ratings = pd.to_numeric(
            df["rating"],
            errors="coerce"
        )

        invalid_ratings = int(
            (
                ratings.notna()
                & ((ratings < 0) | (ratings > 10))
            ).sum()
        )

        results["invalid_ratings"] = invalid_ratings

        logger.info(
            "Ratings outside 0-10: %s",
            invalid_ratings
        )

    return results


def validate_duplicates(df):
    """Identify duplicate movie records."""

    if "title" not in df.columns:
        return {"duplicate_titles": None}

    temp = df.copy()

    temp["_normalized_title"] = (
        temp["title"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    duplicate_titles = int(
        temp.duplicated(
            subset=["_normalized_title"],
            keep=False
        ).sum()
    )

    logger.info(
        "Records sharing a normalized title: %s",
        duplicate_titles
    )

    return {
        "duplicate_titles": duplicate_titles
    }


def validate_dataset_sources(df):
    """Check movie counts by source dataset."""

    if "source_dataset" not in df.columns:
        return {}

    source_counts = (
        df["source_dataset"]
        .fillna("Unknown")
        .value_counts()
        .to_dict()
    )

    logger.info("Dataset source counts:")

    for source, count in source_counts.items():
        logger.info("%s: %s", source, count)

    return source_counts


def generate_validation_report(df):
    """Run all validation checks."""

    logger.info("========== FEELFLIX DATA VALIDATOR ==========")

    results = {}

    results["total_movies"] = len(df)
    results["total_columns"] = len(df.columns)

    results["columns"] = validate_columns(df)
    results["titles"] = validate_titles(df)
    results["release_years"] = validate_release_years(df)
    results["numeric_fields"] = validate_numeric_fields(df)
    results["duplicates"] = validate_duplicates(df)
    results["sources"] = validate_dataset_sources(df)

    missing_required = results["columns"]["missing_required"]

    title_errors = results["titles"]

    has_title_errors = (
        title_errors.get("missing_titles", 0) > 0
        or title_errors.get("empty_titles", 0) > 0
    )

    results["is_valid"] = (
        not missing_required
        and not has_title_errors
    )

    return results


def print_validation_summary(results):
    """Display final validation summary."""

    print("\n========== VALIDATION SUMMARY ==========")

    print("Total movies:", results["total_movies"])
    print("Total columns:", results["total_columns"])

    print(
        "Missing required columns:",
        results["columns"]["missing_required"]
    )

    print(
        "Missing titles:",
        results["titles"].get("missing_titles")
    )

    print(
        "Missing release years:",
        results["release_years"].get(
            "missing_release_years"
        )
    )

    print(
        "Duplicate-title records:",
        results["duplicates"].get("duplicate_titles")
    )

    print(
        "Validation status:",
        "PASSED" if results["is_valid"] else "FAILED"
    )

    print("========================================")


def validate_movie_dataset(file_path=MERGED_DATA_PATH):
    """Main validation function."""

    df = load_merged_dataset(file_path)

    results = generate_validation_report(df)

    print_validation_summary(results)

    return results


if __name__ == "__main__":

    try:
        validate_movie_dataset()

    except Exception as error:
        logger.exception(
            "Dataset validation failed: %s",
            error
        )
