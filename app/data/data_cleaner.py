
"""
FeelFlix - Movie Data Cleaner

Cleans movie datasets from different sources.

Main responsibilities:
1. Standardize column names.
2. Detect common movie fields.
3. Clean movie titles and text.
4. Handle missing values.
5. Convert year, runtime, ratings and other numeric fields.
6. Normalize genres and languages.
7. Identify duplicate movies.
8. Preserve original dataset columns.

The original CSV files are never modified.
"""

import ast
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.data.data_loader import load_movie_datasets


# ============================================================
# 1. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. STANDARD MOVIE COLUMNS
# ============================================================

STANDARD_COLUMNS = [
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
]


# Different datasets may use different names for the same field.
COLUMN_ALIASES = {
    "title": [
        "title",
        "movie_title",
        "movie_name",
        "name",
    ],

    "original_title": [
        "original_title",
        "original_name",
    ],

    "release_date": [
        "release_date",
        "released",
        "date",
        "releasedate",  # BollywoodMovieDetail.csv: releaseDate
    ],

    "release_year": [
        "release_year",
        "year",
        "release_years",
        "releaseyear",  # BollywoodMovieDetail.csv: releaseYear
    ],

    "language": [
        "language",
        "original_language",
        "lang",
    ],

    "overview": [
        "overview",
        "description",
        "plot",
        "storyline",
        "synopsis",
        "summary",
    ],

    "tagline": [
        "tagline",
        "tag_line",
    ],

    "genres": [
        "genres",
        "genre",
        "movie_genres",
        "category",
        "categories",
    ],

    "keywords": [
        "keywords",
        "keyword",
        "tags",
    ],

    "runtime": [
        "runtime",
        "duration",
        "movie_duration",
        "length",
    ],

    "rating": [
        "rating",
        "vote_average",
        "imdb_rating",
        "score",
    ],

    "vote_count": [
        "vote_count",
        "votes",
        "rating_count",
    ],

    "popularity": [
        "popularity",
    ],

    "budget": [
        "budget",
    ],

    "revenue": [
        "revenue",
        "box_office",
    ],

    "cast": [
        "cast",
        "actors",
        "actor",
        "stars",
        "starring",
    ],

    "director": [
        "director",
        "directors",
    ],

    "production_companies": [
        "production_companies",
        "production_company",
        "studios",
    ],

    "poster_path": [
        "poster_path",
        "poster",
        "poster_url",
    ],

    "backdrop_path": [
        "backdrop_path",
        "backdrop",
        "backdrop_url",
    ],
}


# ============================================================
# 3. STANDARDIZE COLUMN NAMES
# ============================================================

def standardize_column_name(column_name):
    """
    Convert column names into lowercase snake_case.

    Example:
        Movie Title -> movie_title
        Vote Average -> vote_average
    """

    column_name = str(column_name).strip().lower()

    column_name = re.sub(
        r"[^a-z0-9]+",
        "_",
        column_name,
    )

    return column_name.strip("_")


def standardize_column_names(dataframe):
    """
    Standardize all column names in a DataFrame.
    """

    dataframe = dataframe.copy()

    dataframe.columns = [
        standardize_column_name(column)
        for column in dataframe.columns
    ]

    return dataframe


# ============================================================
# 4. CLEAN TEXT VALUES
# ============================================================

def clean_text(value):
    """
    Remove unnecessary spaces and invalid text values.
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() in {
        "",
        "nan",
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "-",
    }:
        return None

    value = re.sub(r"\s+", " ", value)

    return value


# ============================================================
# 5. CLEAN LIST AND JSON-LIKE VALUES
# ============================================================

def extract_list_values(value):
    """
    Convert list-like movie metadata into readable text.

    Supports:
        ['Action', 'Drama']
        [{"id": 1, "name": "Action"}]
        "Action, Drama"

    Returns:
        Comma-separated string or None.
    """

    if value is None:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    if isinstance(value, (list, tuple, set)):
        items = list(value)

    else:
        value = clean_text(value)

        if value is None:
            return None

        items = None

        # Try parsing JSON/Python-style list strings.
        if value.startswith(("[", "(")):
            try:
                parsed = ast.literal_eval(value)

                if isinstance(parsed, (list, tuple, set)):
                    items = list(parsed)

            except (ValueError, SyntaxError):
                items = None

        if items is None:
            items = value.split(",")

    cleaned_items = []

    for item in items:

        if isinstance(item, dict):
            item = (
                item.get("name")
                or item.get("title")
                or item.get("original_name")
            )

        item = clean_text(item)

        if item and item not in cleaned_items:
            cleaned_items.append(item)

    if not cleaned_items:
        return None

    return ", ".join(cleaned_items)


# ============================================================
# 6. CONVERT NUMERIC VALUES
# ============================================================

def clean_numeric_column(series):
    """
    Convert a column into numeric values.

    Invalid values become NaN.
    """

    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce",
    )


# ============================================================
# 7. EXTRACT RELEASE YEAR
# ============================================================

def extract_release_year(dataframe):
    """
    Extract release year from release_date.

    If release_date is missing or invalid,
    use an existing release_year column.
    """

    release_dates = pd.to_datetime(
        dataframe["release_date"],
        errors="coerce",
    )

    years_from_date = release_dates.dt.year

    if "release_year" in dataframe.columns:

        existing_years = clean_numeric_column(
            dataframe["release_year"]
        )

        years = years_from_date.fillna(existing_years)

    else:
        years = years_from_date

    # Keep only plausible release years.
    years = years.where(
        years.between(1888, pd.Timestamp.now().year + 2)
    )

    dataframe["release_year"] = years.astype("Int64")

    return dataframe


# ============================================================
# 8. DETECT AND MAP MOVIE COLUMNS
# ============================================================

def map_movie_columns(dataframe):
    """
    Detect common movie fields and create standardized columns.

    Original columns are preserved.

    If multiple aliases exist, fill missing values from
    the available alternatives.
    """

    dataframe = dataframe.copy()

    for standard_name, aliases in COLUMN_ALIASES.items():

        available_columns = [
            alias
            for alias in aliases
            if alias in dataframe.columns
        ]

        if not available_columns:
            continue

        # Prefer the first available alias.
        result = dataframe[available_columns[0]].copy()

        # Fill missing values from other aliases.
        for column in available_columns[1:]:
            result = result.combine_first(
                dataframe[column]
            )

        dataframe[standard_name] = result

    # Add missing standard columns.
    for column in STANDARD_COLUMNS:

        if column not in dataframe.columns:
            dataframe[column] = None

    return dataframe


# ============================================================
# 9. CLEAN MOVIE TITLES
# ============================================================

def clean_movie_titles(dataframe):
    """
    Clean movie title and original title.
    """

    dataframe["title"] = dataframe["title"].apply(clean_text)

    dataframe["original_title"] = (
        dataframe["original_title"].apply(clean_text)
    )

    # Use original title if regular title is unavailable.
    dataframe["title"] = dataframe["title"].fillna(
        dataframe["original_title"]
    )

    return dataframe


# ============================================================
# 10. CLEAN MOVIE TEXT FIELDS
# ============================================================

def clean_movie_text(dataframe):
    """
    Clean descriptions, taglines and other text fields.
    """

    text_columns = [
        "overview",
        "tagline",
        "director",
        "poster_path",
        "backdrop_path",
    ]

    for column in text_columns:
        dataframe[column] = dataframe[column].apply(clean_text)

    return dataframe


# ============================================================
# 11. CLEAN GENRES AND KEYWORDS
# ============================================================

def clean_movie_categories(dataframe):
    """
    Normalize genres, keywords, cast and production companies.
    """

    list_columns = [
        "genres",
        "keywords",
        "cast",
        "production_companies",
    ]

    for column in list_columns:

        dataframe[column] = dataframe[column].apply(
            extract_list_values
        )

    return dataframe


# ============================================================
# 12. CLEAN LANGUAGE
# ============================================================

def clean_language(dataframe):
    """
    Normalize language codes and names.

    Examples:
        en -> en
        hi -> hi
        English -> English
        Hindi -> Hindi

    We preserve the actual language value rather than
    guessing a language from a movie title.
    """

    dataframe["language"] = dataframe["language"].apply(
        clean_text
    )

    return dataframe


# ============================================================
# 13. CLEAN NUMERIC MOVIE FIELDS
# ============================================================

def clean_numeric_fields(dataframe):
    """
    Convert numeric movie information into numeric types.
    """

    numeric_columns = [
        "runtime",
        "rating",
        "vote_count",
        "popularity",
        "budget",
        "revenue",
    ]

    for column in numeric_columns:

        dataframe[column] = clean_numeric_column(
            dataframe[column]
        )

    # Invalid values should not be used.
    dataframe.loc[
        dataframe["runtime"] <= 0,
        "runtime",
    ] = np.nan

    dataframe.loc[
        dataframe["rating"] < 0,
        "rating",
    ] = np.nan

    dataframe.loc[
        dataframe["rating"] > 10,
        "rating",
    ] = np.nan

    dataframe.loc[
        dataframe["vote_count"] < 0,
        "vote_count",
    ] = np.nan

    dataframe.loc[
        dataframe["popularity"] < 0,
        "popularity",
    ] = np.nan

    dataframe.loc[
        dataframe["budget"] < 0,
        "budget",
    ] = np.nan

    dataframe.loc[
        dataframe["revenue"] < 0,
        "revenue",
    ] = np.nan

    return dataframe


# ============================================================
# 14. CLEAN RELEASE DATE AND YEAR
# ============================================================

def clean_release_information(dataframe):
    """
    Clean release date and extract release year.
    """

    dataframe["release_date"] = pd.to_datetime(
        dataframe["release_date"],
        errors="coerce",
    )

    dataframe = extract_release_year(dataframe)

    return dataframe


# ============================================================
# 15. REMOVE INVALID MOVIE RECORDS
# ============================================================

def remove_invalid_movies(dataframe):
    """
    Remove records without a usable movie title.

    We do not remove movies just because their overview,
    genre, rating or other optional information is missing.
    """

    before = len(dataframe)

    dataframe = dataframe[
        dataframe["title"].notna()
    ].copy()

    dataframe = dataframe[
        dataframe["title"].str.strip() != ""
    ].copy()

    removed = before - len(dataframe)

    logger.info(
        "Removed %s records without a valid title.",
        removed,
    )

    return dataframe


# ============================================================
# 16. REMOVE DUPLICATES
# ============================================================

def remove_duplicate_movies(dataframe):
    """
    Remove duplicate movies within one dataset.

    Uses normalized title + release year when the year
    is available. If the year is unavailable, uses title.

    Does not compare movies across different datasets.
    That will be handled by data_merger.py.
    """

    dataframe = dataframe.copy()

    before = len(dataframe)

    normalized_titles = (
        dataframe["title"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    years = dataframe["release_year"].astype("string")

    dataframe["_duplicate_key"] = np.where(
        years.notna(),
        normalized_titles + "_" + years.fillna(""),
        normalized_titles,
    )

    dataframe = dataframe.drop_duplicates(
        subset=["_duplicate_key"],
        keep="first",
    )

    dataframe = dataframe.drop(
        columns=["_duplicate_key"]
    )

    removed = before - len(dataframe)

    logger.info(
        "Removed %s duplicate movie records.",
        removed,
    )

    return dataframe


# ============================================================
# 17. CLEAN ONE DATASET
# ============================================================

def clean_dataset(dataframe, dataset_name="unknown"):
    """
    Apply all cleaning steps to one movie dataset.

    Args:
        dataframe: Raw Pandas DataFrame.
        dataset_name: Name of the original dataset.

    Returns:
        Cleaned Pandas DataFrame.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "Input must be a Pandas DataFrame."
        )

    logger.info(
        "Starting cleaning: %s",
        dataset_name,
    )

    dataframe = dataframe.copy()

    original_rows = len(dataframe)

    # 1. Standardize column names.
    dataframe = standardize_column_names(dataframe)

    # 2. Map different source columns to standard names.
    dataframe = map_movie_columns(dataframe)

    # 3. Clean movie titles.
    dataframe = clean_movie_titles(dataframe)

    # 4. Clean descriptions and text.
    dataframe = clean_movie_text(dataframe)

    # 5. Normalize genres and list-like metadata.
    dataframe = clean_movie_categories(dataframe)

    # 6. Clean language.
    dataframe = clean_language(dataframe)

    # 7. Clean numerical fields.
    dataframe = clean_numeric_fields(dataframe)

    # 8. Clean release date and year.
    dataframe = clean_release_information(dataframe)

    # 9. Remove records without a valid title.
    dataframe = remove_invalid_movies(dataframe)

    # 10. Remove duplicates inside this dataset.
    dataframe = remove_duplicate_movies(dataframe)

    # 11. Track source dataset.
    dataframe["source_dataset"] = dataset_name

    # Reset row indexes.
    dataframe = dataframe.reset_index(drop=True)

    logger.info(
        "Finished cleaning %s | Original rows: %s | Clean rows: %s",
        dataset_name,
        original_rows,
        len(dataframe),
    )

    return dataframe


# ============================================================
# 18. CLEAN ALL DATASETS
# ============================================================

def clean_all_datasets(raw_datasets=None):
    """
    Clean all loaded movie datasets separately.

    Returns:
        Dictionary containing cleaned DataFrames.
    """

    if raw_datasets is None:
        raw_datasets = load_movie_datasets()

    if not raw_datasets:
        logger.warning("No datasets available for cleaning.")
        return {}

    cleaned_datasets = {}

    for dataset_name, dataframe in raw_datasets.items():

        try:
            cleaned_datasets[dataset_name] = clean_dataset(
                dataframe=dataframe,
                dataset_name=dataset_name,
            )

        except Exception as error:
            logger.exception(
                "Could not clean dataset %s: %s",
                dataset_name,
                error,
            )

    return cleaned_datasets


# ============================================================
# 19. DISPLAY CLEANING SUMMARY
# ============================================================

def get_cleaning_summary(raw_datasets, cleaned_datasets):
    """
    Compare original and cleaned dataset sizes.
    """

    summary = []

    for name, cleaned_df in cleaned_datasets.items():

        raw_df = raw_datasets.get(name)

        original_rows = (
            len(raw_df)
            if raw_df is not None
            else 0
        )

        cleaned_rows = len(cleaned_df)

        summary.append({
            "dataset": name,
            "original_rows": original_rows,
            "cleaned_rows": cleaned_rows,
            "removed_rows": original_rows - cleaned_rows,
            "columns_after_cleaning": len(cleaned_df.columns),
        })

    return pd.DataFrame(summary)


# ============================================================
# 20. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\n========== FEELFLIX DATA CLEANER ==========\n")

    # Load original datasets.
    raw_datasets = load_movie_datasets()

    # Clean datasets separately.
    cleaned_datasets = clean_all_datasets(raw_datasets)

    # Display cleaning summary.
    summary = get_cleaning_summary(
        raw_datasets,
        cleaned_datasets,
    )

    print("\nCLEANING SUMMARY")
    print(summary.to_string(index=False))

    # Display cleaned dataset samples.
    for name, dataframe in cleaned_datasets.items():

        print(f"\n========== {name} ==========")

        print("Shape:", dataframe.shape)

        print("\nStandardized movie columns:")

        print(
            dataframe[STANDARD_COLUMNS]
            .head(5)
            .to_string(index=False)
        )

    print("\n========== CLEANING COMPLETED ==========\n")

    
# ============================================================
# 21. VALIDATE POSTER URLS
# ============================================================

def validate_poster_urls(dataframe):
    """
    Validate poster URLs without downloading images.

    Keeps only HTTP/HTTPS URLs.
    Invalid or missing URLs become None.
    """

    dataframe = dataframe.copy()

    if "poster_path" not in dataframe.columns:
        return dataframe

    def is_valid_url(value):
        value = clean_text(value)

        if value is None:
            return None

        if re.match(r"^https?://", value, flags=re.IGNORECASE):
            return value

        return None

    dataframe["poster_path"] = (
        dataframe["poster_path"].apply(is_valid_url)
    )

    return dataframe


# ============================================================
# 22. CLEAN TMDB KAGGLE DATASET
# ============================================================

def clean_mymoviedb_dataset(
    file_path="datasets/raw/mymoviedb.csv",
    save_processed=True,
):
    """
    Clean the additional MyMovieDB CSV dataset.

    Original CSV is never modified.

    Returns:
        Cleaned Pandas DataFrame.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    logger.info("Loading MyMovieDB dataset: %s", file_path)

    try:
        raw_dataframe = pd.read_csv(
            file_path,
            engine="python",
            on_bad_lines="warn",
            encoding="utf-8",
        )

    except UnicodeDecodeError:
        raw_dataframe = pd.read_csv(
            file_path,
            engine="python",
            on_bad_lines="warn",
            encoding="latin-1",
        )

    original_rows = len(raw_dataframe)

    # Use the existing cleaning pipeline.
    cleaned_dataframe = clean_dataset(
        raw_dataframe,
        dataset_name="mymoviedb",
    )

    # Validate poster URLs.
    cleaned_dataframe = validate_poster_urls(
        cleaned_dataframe
    )

    # Preserve valid release dates and years.
    cleaned_dataframe["release_date"] = pd.to_datetime(
        cleaned_dataframe["release_date"],
        errors="coerce",
    )

    # Keep source information.
    cleaned_dataframe["data_source"] = "mymoviedb"

    # Generate cleaning report.
    report = {
        "original_records": original_rows,
        "cleaned_records": len(cleaned_dataframe),
        "removed_records": (
            original_rows - len(cleaned_dataframe)
        ),
        "valid_posters": int(
            cleaned_dataframe["poster_path"].notna().sum()
        ),
        "missing_overviews": int(
            cleaned_dataframe["overview"].isna().sum()
        ),
        "missing_genres": int(
            cleaned_dataframe["genres"].isna().sum()
        ),
        "missing_ratings": int(
            cleaned_dataframe["rating"].isna().sum()
        ),
        "duplicate_title_year": int(
            cleaned_dataframe.duplicated(
                ["title", "release_year"]
            ).sum()
        ),
    }

    print("\n========== MYMOVIEDB CLEANING REPORT ==========")

    for key, value in report.items():
        print(f"{key}: {value}")

    # Save only to processed directory.
    if save_processed:

        output_directory = Path("datasets/processed")
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_directory / "mymoviedb_cleaned.csv"
        )

        cleaned_dataframe.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Cleaned dataset saved to %s",
            output_path,
        )

    return cleaned_dataframe

