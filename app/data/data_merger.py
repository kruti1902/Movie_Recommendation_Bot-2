
"""
FeelFlix - Movie Data Merger

Combines cleaned movie datasets into one dataset.
"""

import logging
from pathlib import Path

import pandas as pd

from app.data.data_cleaner import clean_all_datasets

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA_DIR = PROJECT_ROOT / "datasets" / "processed"

OUTPUT_FILE = PROCESSED_DATA_DIR / "merged_movies.csv"


# Columns required in the final dataset
FINAL_COLUMNS = [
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
    "source_dataset"
]


def prepare_dataset(df, source_name):
    """Keep standardized columns and identify the source."""

    df = df.copy()

    df["source_dataset"] = source_name

    for column in FINAL_COLUMNS:
        if column not in df.columns:
            df[column] = None

    return df[FINAL_COLUMNS]


def merge_movie_datasets(cleaned_datasets):
    """Combine all cleaned movie datasets."""

    if not cleaned_datasets:
        raise ValueError("No cleaned datasets were provided.")

    prepared_datasets = []

    for source_name, df in cleaned_datasets.items():

        logger.info(
            "Preparing %s | Rows: %s",
            source_name,
            len(df)
        )

        prepared_df = prepare_dataset(df, source_name)

        prepared_datasets.append(prepared_df)

    merged_df = pd.concat(
        prepared_datasets,
        ignore_index=True
    )

    logger.info(
        "Total records after merging: %s",
        len(merged_df)
    )

    return merged_df


def identify_cross_dataset_duplicates(df):
    """Identify possible duplicates using normalized title and year."""

    df = df.copy()

    normalized_title = (
        df["title"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    year = df["release_year"].astype("string").fillna("")

    df["_duplicate_key"] = normalized_title + "_" + year

    duplicate_mask = (
        df["_duplicate_key"].ne("_")
        & df.duplicated(subset=["_duplicate_key"], keep=False)
    )

    duplicates = df[duplicate_mask].copy()

    df.drop(columns=["_duplicate_key"], inplace=True)
    duplicates.drop(columns=["_duplicate_key"], inplace=True)

    logger.info(
        "Potential cross-dataset duplicate records: %s",
        len(duplicates)
    )

    return df, duplicates


def save_merged_dataset(df):
    """Save merged dataset as CSV."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    logger.info("Merged dataset saved to: %s", OUTPUT_FILE)


def run_merger():
    """Run the complete merging pipeline."""

    logger.info("========== FEELFLIX DATA MERGER ==========")

    cleaned_datasets = clean_all_datasets()

    merged_df = merge_movie_datasets(cleaned_datasets)

    merged_df, duplicates = identify_cross_dataset_duplicates(
        merged_df
    )

    save_merged_dataset(merged_df)

    print("\n========== MERGE SUMMARY ==========")

    print(f"Total merged movies: {len(merged_df)}")
    print(f"Potential duplicate records: {len(duplicates)}")
    print(f"Total columns: {len(merged_df.columns)}")

    print("\nDataset source counts:")
    print(merged_df["source_dataset"].value_counts())

    print("\nFirst 5 movies:")
    print(
        merged_df[
            ["title", "release_year", "language", "source_dataset"]
        ].head()
    )

    print("\n===================================")

    return merged_df


if __name__ == "__main__":
    run_merger()
