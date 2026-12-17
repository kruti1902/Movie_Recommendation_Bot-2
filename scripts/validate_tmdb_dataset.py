
import pandas as pd
import json
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "datasets/processed/tmdb_movies_cleaned.csv"
)

OUTPUT_DIR = Path("datasets/processed")

REPORT_FILE = OUTPUT_DIR / "tmdb_validation_report.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 2. LOAD CLEANED DATASET
# ============================================================

heading("STEP 1: LOADING CLEANED DATASET")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Cleaned dataset not found. Run the cleaning script first."
    )

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Total records:", len(df))
print("Total columns:", len(df.columns))


# ============================================================
# 3. CHECK REQUIRED FIELDS
# ============================================================

heading("STEP 2: REQUIRED FIELD VALIDATION")

required = [
    "id",
    "title",
    "overview",
    "release_date",
    "genres",
    "original_language"
]

required_report = {}

for column in required:
    missing = int(df[column].isna().sum())
    percentage = round(missing / len(df) * 100, 2)

    required_report[column] = {
        "missing": missing,
        "missing_percentage": percentage
    }

    print(
        f"{column}: {missing} missing ({percentage}%)"
    )


# ============================================================
# 4. CHECK INVALID MOVIE RECORDS
# ============================================================

heading("STEP 3: INVALID RECORD CHECK")

print("Missing TMDB IDs:", df["id"].isna().sum())
print("Duplicate TMDB IDs:", df["id"].duplicated().sum())
print("Missing titles:", df["title"].isna().sum())

empty_titles = df["title"].fillna("").str.strip().eq("")

print("Empty titles:", empty_titles.sum())

print(
    "Invalid TMDB IDs:",
    (pd.to_numeric(df["id"], errors="coerce") <= 0).sum()
)


# ============================================================
# 5. CHECK OVERVIEW QUALITY
# ============================================================

heading("STEP 4: STORYLINE / OVERVIEW QUALITY")

overview = df["overview"].fillna("").str.strip()

print("Missing overviews:", overview.eq("").sum())
print("Overviews under 20 characters:", overview.str.len().lt(20).sum())
print("Overviews above 500 characters:", overview.str.len().gt(500).sum())

print("\nExample overviews:")

for item in overview[overview.ne("")].head(5):
    print("-", item)


# ============================================================
# 6. CHECK GENRE QUALITY
# ============================================================

heading("STEP 5: GENRE QUALITY")

genres = df["genres"].fillna("").str.strip()

print("Missing genres:", genres.eq("").sum())

print("\nMost common genre combinations:")

print(
    genres[genres.ne("")]
    .value_counts()
    .head(20)
    .to_string()
)


# ============================================================
# 7. CHECK RATINGS
# ============================================================

heading("STEP 6: RATING QUALITY")

for column in ["vote_average", "averageRating"]:
    values = pd.to_numeric(df[column], errors="coerce")

    print(f"\n{column}")
    print("Missing:", values.isna().sum())
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Average:", round(values.mean(), 2))


# ============================================================
# 8. CHECK RUNTIME
# ============================================================

heading("STEP 7: RUNTIME QUALITY")

runtime = pd.to_numeric(
    df["runtime"],
    errors="coerce"
)

print("Missing runtime:", runtime.isna().sum())
print("Zero runtime:", (runtime == 0).sum())
print("Negative runtime:", (runtime < 0).sum())

print("\nRuntime statistics:")
print(runtime.describe().to_string())


# ============================================================
# 9. CHECK RELEASE YEARS
# ============================================================

heading("STEP 8: RELEASE YEAR VALIDATION")

dates = pd.to_datetime(
    df["release_date"],
    errors="coerce"
)

years = dates.dt.year

print("Missing or invalid dates:", dates.isna().sum())
print("Oldest year:", years.min())
print("Latest year:", years.max())

print("\nMovies by release decade:")

decades = (years.dropna() // 10 * 10).astype(int)

print(
    decades.value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# 10. CHECK LANGUAGE COVERAGE
# ============================================================

heading("STEP 9: LANGUAGE COVERAGE")

print(
    df["original_language"]
    .value_counts()
    .head(30)
    .to_string()
)


# ============================================================
# 11. CHECK POPULARITY AND VOTES
# ============================================================

heading("STEP 10: POPULARITY AND VOTE QUALITY")

for column in [
    "popularity",
    "vote_count",
    "numVotes"
]:
    values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    print(f"\n{column}")
    print(values.describe().to_string())
    print("Negative values:", (values < 0).sum())


# ============================================================
# 12. CHECK SAMPLE RECORDS
# ============================================================

heading("STEP 11: SAMPLE MOVIE RECORDS")

sample_columns = [
    "id",
    "title",
    "release_date",
    "original_language",
    "genres",
    "overview",
    "vote_average",
    "runtime"
]

print(
    df[sample_columns]
    .sample(min(10, len(df)), random_state=42)
    .to_string(index=False)
)


# ============================================================
# 13. FINAL VALIDATION REPORT
# ============================================================

heading("STEP 12: FINAL VALIDATION SUMMARY")

report = {
    "total_records": int(len(df)),
    "unique_tmdb_ids": int(df["id"].nunique()),
    "duplicate_tmdb_id_records": int(df["id"].duplicated().sum()),
    "missing_titles": int(df["title"].isna().sum()),
    "missing_overviews": int(df["overview"].isna().sum()),
    "missing_genres": int(df["genres"].isna().sum()),
    "missing_release_dates": int(dates.isna().sum()),
    "missing_runtime": int(runtime.isna().sum()),
    "missing_original_language": int(df["original_language"].isna().sum()),
    "required_field_report": required_report
}

print(json.dumps(report, indent=4))

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)

print("\nValidation report saved:", REPORT_FILE)

heading("DATASET VALIDATION COMPLETED")
