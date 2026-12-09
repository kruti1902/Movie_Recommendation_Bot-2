
"""
FeelFlix - Movie Data Loader

Responsibilities:
1. Find CSV files inside datasets/raw.
2. Load CSV files using Pandas.
3. Handle common encoding problems.
4. Return loaded datasets as DataFrames.
5. Provide useful information about loaded datasets.

This file does not clean or merge movie records.
Those tasks belong to separate modules.
"""

from pathlib import Path
import logging

import pandas as pd


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"


# ------------------------------------------------------------
# 2. LOGGING
# ------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# 3. CREATE DATA FOLDER
# ------------------------------------------------------------

def ensure_raw_directory():
    """
    Create datasets/raw if it does not exist.
    """

    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return RAW_DATA_DIR


# ------------------------------------------------------------
# 4. FIND CSV FILES
# ------------------------------------------------------------

def discover_csv_files(directory=None):
    """
    Find all CSV files in the raw datasets directory.

    Returns:
        List of CSV file paths.
    """

    if directory is None:
        directory = RAW_DATA_DIR

    directory = Path(directory)

    if not directory.exists():
        logger.warning(
            "Dataset directory does not exist: %s",
            directory,
        )
        return []

    csv_files = sorted(directory.glob("*.csv"))

    logger.info(
        "Found %s CSV file(s).",
        len(csv_files),
    )

    return csv_files


# ------------------------------------------------------------
# 5. LOAD A SINGLE CSV FILE
# ------------------------------------------------------------

def load_csv_file(file_path):
    """
    Load one CSV file into a Pandas DataFrame.

    Supports common CSV encodings.

    Args:
        file_path: Path of the CSV file.

    Returns:
        Pandas DataFrame.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported file format: {file_path.suffix}"
        )

    encodings = [
        "utf-8",
        "utf-8-sig",
        "latin1",
    ]

    last_error = None

    for encoding in encodings:

        try:
            dataframe = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
            )

            if dataframe.empty:
                logger.warning(
                    "CSV file is empty: %s",
                    file_path.name,
                )

            else:
                logger.info(
                    "Loaded %s | Rows: %s | Columns: %s",
                    file_path.name,
                    len(dataframe),
                    len(dataframe.columns),
                )

            return dataframe

        except UnicodeDecodeError as error:
            last_error = error
            continue

        except pd.errors.ParserError as error:
            last_error = error

            # Retry with the Python CSV parser.
            try:
                dataframe = pd.read_csv(
                    file_path,
                    encoding=encoding,
                    low_memory=False,
                    engine="python",
                )

                logger.info(
                    "Loaded %s using Python CSV parser.",
                    file_path.name,
                )

                return dataframe

            except Exception as retry_error:
                last_error = retry_error
                continue

    raise ValueError(
        f"Unable to read CSV file {file_path.name}: {last_error}"
    )


# ------------------------------------------------------------
# 6. LOAD ALL DATASETS
# ------------------------------------------------------------

def load_all_datasets(directory=None):
    """
    Load every CSV file from datasets/raw.

    Returns:
        Dictionary containing DataFrames.

    Example:
        {
            "Bollywood": dataframe,
            "movies": dataframe
        }
    """

    if directory is None:
        directory = RAW_DATA_DIR

    ensure_raw_directory()

    csv_files = discover_csv_files(directory)

    if not csv_files:
        logger.warning(
            "No CSV files found. Add your Kaggle datasets "
            "to datasets/raw."
        )

        return {}

    datasets = {}

    for file_path in csv_files:

        dataset_name = file_path.stem

        try:
            dataframe = load_csv_file(file_path)

            datasets[dataset_name] = dataframe

        except Exception as error:
            logger.error(
                "Failed to load %s: %s",
                file_path.name,
                error,
            )

    return datasets


# ------------------------------------------------------------
# 7. DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

def get_dataset_info(dataframe):
    """
    Return basic information about a loaded DataFrame.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "Expected a Pandas DataFrame."
        )

    return {
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "column_names": dataframe.columns.tolist(),
        "missing_values": dataframe.isnull().sum().to_dict(),
        "duplicate_rows": int(dataframe.duplicated().sum()),
    }


# ------------------------------------------------------------
# 8. LOAD DATASETS WITH INFORMATION
# ------------------------------------------------------------

def load_movie_datasets():
    """
    Main function used by the FeelFlix data pipeline.

    Loads all CSV datasets and displays their basic information.

    Returns:
        Dictionary of dataset names and DataFrames.
    """

    datasets = load_all_datasets()

    for dataset_name, dataframe in datasets.items():

        info = get_dataset_info(dataframe)

        logger.info(
            "Dataset: %s | Rows: %s | Columns: %s | Duplicates: %s",
            dataset_name,
            info["rows"],
            info["columns"],
            info["duplicate_rows"],
        )

    return datasets


# ------------------------------------------------------------
# 9. TEST DATA LOADER DIRECTLY
# ------------------------------------------------------------

if __name__ == "__main__":

    print("\n========== FEELFLIX DATA LOADER ==========\n")

    datasets = load_movie_datasets()

    if not datasets:
        print("No datasets loaded.")
        print("Please place your CSV files inside datasets/raw.")

    else:
        for name, dataframe in datasets.items():

            print(f"\nDataset: {name}")
            print("-" * 45)

            print("Shape:", dataframe.shape)

            print("\nColumns:")
            print(dataframe.columns.tolist())

            print("\nFirst 3 rows:")
            print(dataframe.head(3).to_string(index=False))

    print("\n========== DATA LOADING FINISHED ==========\n")


if __name__ == "__main__":

    datasets = load_movie_datasets()

    for name, df in datasets.items():

        print(f"\n========== {name} ==========")
        print("Total Rows:", len(df))
        print("Total Columns:", len(df.columns))
        print("Dataset Size:", round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2), "MB")

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nFirst 5 Rows:")
        print(df.head(5).to_string(index=False))
