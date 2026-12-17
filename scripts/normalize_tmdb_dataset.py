
import pandas as pd
import json
import re
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "datasets/processed/tmdb_movies_cleaned.csv"
)

OUTPUT_DIR = Path("datasets/processed")

OUTPUT_FILE = OUTPUT_DIR / "tmdb_movies_normalized.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 2. LOAD DATASET
# ============================================================

heading("STEP 1: LOADING CLEANED DATASET")

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

print("Records:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# 3. NORMALIZE TITLES
# ============================================================

heading("STEP 2: NORMALIZING MOVIE TITLES")


def normalize_title(value):
    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    value = re.sub(r"\s+", " ", value)

    return value


df["normalized_title"] = df["title"].apply(
    normalize_title
)

df["normalized_original_title"] = (
    df["original_title"].apply(normalize_title)
    if "original_title" in df.columns
    else None
)

print("Title normalization completed.")


# ============================================================
# 4. NORMALIZE RELEASE DATES
# ============================================================

heading("STEP 3: NORMALIZING RELEASE DATES")

df["release_date_parsed"] = pd.to_datetime(
    df["release_date"],
    errors="coerce"
)

df["release_year"] = (
    df["release_date_parsed"].dt.year.astype("Int64")
)

print("Release years extracted.")
print("Missing years:", df["release_year"].isna().sum())


# ============================================================
# 5. NORMALIZE GENRES
# ============================================================

heading("STEP 4: NORMALIZING GENRES")


def parse_list(value):
    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    # Some dataset fields contain JSON arrays.
    try:
        parsed = json.loads(value)

        if isinstance(parsed, list):
            return [
                str(item).strip()
                for item in parsed
                if item is not None and str(item).strip()
            ]

    except (json.JSONDecodeError, TypeError):
        pass

    # Otherwise support comma-separated values.
    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


df["genre_list"] = df["genres"].apply(parse_list)

df["genre_count"] = df["genre_list"].apply(len)

print("Genre lists created.")
print("Movies with no genres:", (df["genre_count"] == 0).sum())


# ============================================================
# 6. NORMALIZE LANGUAGES
# ============================================================

heading("STEP 5: NORMALIZING LANGUAGES")

df["normalized_language"] = (
    df["original_language"]
    .astype("string")
    .str.strip()
    .str.lower()
)

print("Language normalization completed.")

print(
    df["normalized_language"]
    .value_counts()
    .head(15)
    .to_string()
)


# ============================================================
# 7. NORMALIZE RATINGS
# ============================================================

heading("STEP 6: NORMALIZING RATINGS")

numeric_columns = [
    "vote_average",
    "vote_count",
    "averageRating",
    "numVotes",
    "popularity",
    "runtime",
    "budget",
    "revenue"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

print("Numeric fields converted.")


# ============================================================
# 8. CREATE SEARCH TEXT
# ============================================================

heading("STEP 7: CREATING SEARCH TEXT")


def safe_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


search_columns = [
    "title",
    "original_title",
    "tagline",
    "overview",
    "genres",
    "keywords",
    "directors",
    "writers",
    "cast"
]

available_columns = [
    column
    for column in search_columns
    if column in df.columns
]


def create_search_text(row):
    parts = []

    for column in available_columns:
        value = safe_text(row[column])

        if value:
            parts.append(value)

    return " ".join(parts)


df["search_text"] = df.apply(
    create_search_text,
    axis=1
)

df["search_text_length"] = (
    df["search_text"].str.len()
)

print("Search text created.")
print(
    "Empty search texts:",
    (df["search_text_length"] == 0).sum()
)


# ============================================================
# 9. CREATE BASIC MOVIE QUALITY FLAGS
# ============================================================

heading("STEP 8: CREATING DATA QUALITY FLAGS")

df["has_overview"] = (
    df["overview"].notna()
    & df["overview"].astype("string").str.strip().ne("")
)

df["has_genres"] = df["genre_count"] > 0

df["has_release_year"] = (
    df["release_year"].notna()
)

df["has_poster"] = (
    df["poster_path"].notna()
    if "poster_path" in df.columns
    else False
)

df["has_embedding_text"] = (
    df["search_text_length"] > 0
)

print("Quality flags created.")


# ============================================================
# 10. CREATE EMBEDDING INPUT TEXT
# ============================================================

heading("STEP 9: PREPARING EMBEDDING TEXT")

def create_embedding_text(row):

    title = safe_text(row.get("title"))
    overview = safe_text(row.get("overview"))
    tagline = safe_text(row.get("tagline"))
    genres = safe_text(row.get("genres"))
    keywords = safe_text(row.get("keywords"))
    directors = safe_text(row.get("directors"))
    cast = safe_text(row.get("cast"))

    parts = [
        f"Movie: {title}",
        f"Story: {overview}",
        f"Tagline: {tagline}",
        f"Genres: {genres}",
        f"Themes and keywords: {keywords}",
        f"Director: {directors}",
        f"Cast: {cast}"
    ]

    return " ".join(
        part for part in parts
        if part.split(": ", 1)[-1].strip()
    )


df["embedding_text"] = df.apply(
    create_embedding_text,
    axis=1
)

print("Embedding input text prepared.")


# ============================================================
# 11. FINAL NORMALIZED DATASET
# ============================================================

heading("STEP 10: SAVING NORMALIZED DATASET")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Saved:", OUTPUT_FILE)
print("Total records:", len(df))
print("Total columns:", len(df.columns))


# ============================================================
# 12. SAMPLE OUTPUT
# ============================================================

heading("STEP 11: FIRST 5 NORMALIZED MOVIES")

preview_columns = [
    "id",
    "title",
    "release_year",
    "normalized_language",
    "genre_list",
    "has_overview",
    "search_text_length"
]

print(
    df[preview_columns]
    .head(5)
    .to_string(index=False)
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

heading("STEP 12: NORMALIZATION SUMMARY")

summary = {
    "total_movies": int(len(df)),
    "total_columns": int(len(df.columns)),
    "movies_with_overview": int(df["has_overview"].sum()),
    "movies_with_genres": int(df["has_genres"].sum()),
    "movies_with_release_year": int(df["has_release_year"].sum()),
    "movies_with_embedding_text": int(df["has_embedding_text"].sum()),
    "languages": int(df["normalized_language"].nunique()),
    "unique_tmdb_ids": int(df["id"].nunique())
}

print(json.dumps(summary, indent=4))

heading("NORMALIZATION COMPLETED")
print("Original raw dataset preserved.")
print("Cleaned dataset preserved.")
print("Normalized dataset:", OUTPUT_FILE)
