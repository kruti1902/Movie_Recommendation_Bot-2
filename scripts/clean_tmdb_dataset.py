
import pandas as pd
import json
from pathlib import Path
from datetime import datetime

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "datasets/raw/TMDB%20%20IMDB%20Movies%20Dataset.csv"
)

OUTPUT_DIR = Path("datasets/processed")

CLEANED_FILE = OUTPUT_DIR / "tmdb_movies_cleaned.csv"
CONFLICT_FILE = OUTPUT_DIR / "tmdb_duplicate_id_conflicts.csv"
AUDIT_FILE = OUTPUT_DIR / "tmdb_cleaning_audit.json"

CURRENT_DATE = pd.Timestamp.today().normalize()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PRINT SECTION HEADING
# ============================================================

def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 3. LOAD DATASET
# ============================================================

heading("STEP 1: LOADING ORIGINAL DATASET")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

print("Dataset loaded successfully.")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())


# ============================================================
# 4. DISPLAY ORIGINAL DATA
# ============================================================

heading("STEP 2: FIRST 5 ORIGINAL RECORDS")

print(df.head(5).to_string(index=False))


# ============================================================
# 5. INITIAL DATASET INFORMATION
# ============================================================

heading("STEP 3: INITIAL DATASET INFORMATION")

print("\nDataset shape:")
print(df.shape)

print("\nData types:")
print(df.dtypes.to_string())

print("\nMemory usage:")
print(
    round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2),
    "MB"
)

print("\nMissing values:")
print(
    df.isnull().sum()
    .sort_values(ascending=False)
    .to_string()
)


# ============================================================
# 6. CLEAN TEXT VALUES
# ============================================================

heading("STEP 4: CLEANING TEXT AND EMPTY VALUES")

df.columns = df.columns.str.strip()

text_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for column in text_columns:
    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
    )

    df[column] = df[column].replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )

print("Whitespace cleaned.")
print("Empty strings converted to missing values.")


# ============================================================
# 7. CHECK REQUIRED COLUMNS
# ============================================================

heading("STEP 5: VALIDATING REQUIRED COLUMNS")

required_columns = [
    "id",
    "title",
    "release_date",
    "original_language",
    "overview",
    "genres",
    "tconst"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

print("All required columns are available.")


# ============================================================
# 8. CHECK MISSING ESSENTIAL VALUES
# ============================================================

heading("STEP 6: CHECKING ESSENTIAL MOVIE INFORMATION")

print("Missing TMDB IDs:", df["id"].isna().sum())
print("Missing titles:", df["title"].isna().sum())
print("Missing release dates:", df["release_date"].isna().sum())
print("Missing overviews:", df["overview"].isna().sum())
print("Missing languages:", df["original_language"].isna().sum())

# Do not delete records with missing optional information.
# Keep them for possible future enrichment.


# ============================================================
# 9. REMOVE EXACT DUPLICATE ROWS ONLY
# ============================================================

heading("STEP 7: REMOVING EXACT DUPLICATE ROWS")

before_duplicates = len(df)

df = df.drop_duplicates(
    keep="first"
).copy()

removed_duplicates = before_duplicates - len(df)

print("Rows before:", before_duplicates)
print("Rows after:", len(df))
print("Exact duplicate rows removed:", removed_duplicates)


# ============================================================
# 10. TMDB ID DUPLICATE ANALYSIS
# ============================================================

heading("STEP 8: ANALYSING REPEATED TMDB IDs")

valid_ids = df[df["id"].notna()]

repeated_mask = valid_ids.duplicated(
    subset=["id"],
    keep=False
)

repeated_records = valid_ids[repeated_mask].copy()

repeated_groups = repeated_records["id"].nunique()

print("Total unique TMDB IDs:", valid_ids["id"].nunique())
print("Repeated TMDB ID groups:", repeated_groups)
print("Records belonging to repeated groups:", len(repeated_records))
print(
    "Extra repeated records:",
    len(repeated_records) - repeated_groups
)


# ============================================================
# 11. IDENTIFY CONFLICTING TMDB RECORDS
# ============================================================

heading("STEP 9: IDENTIFYING CONFLICTING TMDB RECORDS")

identity_columns = [
    "title",
    "original_title",
    "release_date",
    "tconst",
    "original_language",
    "overview"
]

identity_columns = [
    column
    for column in identity_columns
    if column in df.columns
]

if not repeated_records.empty:

    differences = (
        repeated_records
        .groupby("id")[identity_columns]
        .nunique(dropna=False)
    )

    conflicting_ids = differences[
        differences.gt(1).any(axis=1)
    ].index

    conflict_records = repeated_records[
        repeated_records["id"].isin(conflicting_ids)
    ].copy()

else:
    conflicting_ids = []
    conflict_records = pd.DataFrame(
        columns=df.columns
    )

print("Conflicting TMDB ID groups:", len(conflicting_ids))
print("Records requiring manual review:", len(conflict_records))

if not conflict_records.empty:
    conflict_records.to_csv(
        CONFLICT_FILE,
        index=False
    )

    print("Conflict report saved:", CONFLICT_FILE)

else:
    print("No identity conflicts found.")


# ============================================================
# 12. RELEASE DATE VALIDATION
# ============================================================

heading("STEP 10: VALIDATING RELEASE DATES")

df["release_date_parsed"] = pd.to_datetime(
    df["release_date"],
    errors="coerce"
)

invalid_dates = df["release_date_parsed"].isna().sum()

future_dates = (
    df["release_date_parsed"] > CURRENT_DATE
).sum()

print("Invalid or missing release dates:", invalid_dates)
print("Future release dates:", future_dates)

print("\nFuture release examples:")

future_records = df[
    df["release_date_parsed"] > CURRENT_DATE
]

if not future_records.empty:
    print(
        future_records[
            ["title", "release_date", "original_language"]
        ].head(10).to_string(index=False)
    )
else:
    print("No future release dates found.")


# ============================================================
# 13. LANGUAGE ANALYSIS
# ============================================================

heading("STEP 11: LANGUAGE DISTRIBUTION")

print(
    df["original_language"]
    .value_counts()
    .head(20)
    .to_string()
)


# ============================================================
# 14. GENRE ANALYSIS
# ============================================================

heading("STEP 12: GENRE DISTRIBUTION")

if "genres" in df.columns:

    print(
        df["genres"]
        .value_counts()
        .head(20)
        .to_string()
    )


# ============================================================
# 15. MISSING VALUE REPORT
# ============================================================

heading("STEP 13: FINAL MISSING VALUE REPORT")

missing_report = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": (
        df.isna().mean() * 100
    ).round(2)
})

print(
    missing_report
    .sort_values(
        "missing_percentage",
        ascending=False
    )
    .to_string()
)


# ============================================================
# 16. SAVE CLEANED DATASET
# ============================================================

heading("STEP 14: SAVING CLEANED DATASET")

# Remove the temporary parsed date column.
# Original release_date is preserved.

df = df.drop(
    columns=["release_date_parsed"],
    errors="ignore"
)

df.to_csv(
    CLEANED_FILE,
    index=False
)

print("Cleaned dataset saved successfully.")
print("File:", CLEANED_FILE)


# ============================================================
# 17. FINAL DATASET PREVIEW
# ============================================================

heading("STEP 15: FIRST 5 CLEANED RECORDS")

preview = pd.read_csv(
    CLEANED_FILE,
    nrows=5,
    low_memory=False
)

print(
    preview.to_string(index=False)
)


# ============================================================
# 18. FINAL DATASET STATISTICS
# ============================================================

heading("STEP 16: FINAL DATASET SUMMARY")

summary = {
    "processed_at": datetime.now().isoformat(),
    "original_file": str(INPUT_FILE),
    "cleaned_file": str(CLEANED_FILE),
    "original_records": int(before_duplicates),
    "cleaned_records": int(len(df)),
    "total_columns": int(len(df.columns)),
    "exact_duplicates_removed": int(removed_duplicates),
    "unique_tmdb_ids": int(df["id"].nunique()),
    "repeated_tmdb_id_groups": int(repeated_groups),
    "conflicting_tmdb_id_groups": int(len(conflicting_ids)),
    "missing_titles": int(df["title"].isna().sum()),
    "missing_overviews": int(df["overview"].isna().sum()),
    "missing_release_dates": int(df["release_date"].isna().sum()),
    "future_release_dates": int(future_dates),
    "cleaning_policy": (
        "Only exact duplicate rows removed. "
        "Different records sharing TMDB IDs retained."
    )
}

print(json.dumps(summary, indent=4))

with open(
    AUDIT_FILE,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 19. COMPLETION
# ============================================================

heading("DATASET CLEANING COMPLETED SUCCESSFULLY")

print("Cleaned dataset:", CLEANED_FILE)
print("Conflict report:", CONFLICT_FILE)
print("Audit report:", AUDIT_FILE)

print("\nOriginal dataset has NOT been modified.")
print("PostgreSQL database has NOT been modified.")
print("Ready for the next validation stage.")
