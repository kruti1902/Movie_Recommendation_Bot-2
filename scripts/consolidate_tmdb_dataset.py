
import ast
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "datasets/processed/tmdb_movies_normalized.csv"

OUTPUT_DIR = ROOT / "datasets/processed"

OUTPUT_FILE = OUTPUT_DIR / "tmdb_movies_consolidated.csv"

REVIEW_FILE = OUTPUT_DIR / "tmdb_consolidation_review.csv"

AUDIT_FILE = OUTPUT_DIR / "tmdb_consolidation_audit.json"


# ============================================================
# HELPERS
# ============================================================

def is_missing(value):
    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip()

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def get_values(series):
    values = []

    for value in series:
        if is_missing(value):
            continue

        value = str(value).strip()

        if value not in values:
            values.append(value)

    return values


def merge_text(series):
    values = get_values(series)
    return " | ".join(values) if values else None


def merge_cast(series):
    actors = []
    seen = set()

    for value in series:
        if is_missing(value):
            continue

        names = [name.strip() for name in str(value).split(",")]

        for name in names:
            if not name:
                continue

            key = name.casefold()

            if key not in seen:
                seen.add(key)
                actors.append(name)

    return ", ".join(actors) if actors else None


def choose_best_record(group):
    """
    Select the most complete record as the base.
    Other records contribute missing metadata.
    """

    quality_columns = [
        "overview",
        "genres",
        "release_date",
        "poster_path",
        "cast",
        "directors",
        "keywords",
        "tagline",
    ]

    scores = pd.Series(0, index=group.index)

    for column in quality_columns:
        if column in group.columns:
            scores += group[column].notna().astype(int)

    if "overview" in group.columns:
        scores += group["overview"].fillna("").str.len().gt(100).astype(int)

    if "poster_path" in group.columns:
        scores += group["poster_path"].notna().astype(int)

    return group.loc[scores.idxmax()].copy()


# ============================================================
# LOAD DATA
# ============================================================

def main():

    print("\n========== TMDB CONSOLIDATION ==========")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    initial_count = len(df)

    print("Input records:", initial_count)

    if "id" not in df.columns:
        raise ValueError("TMDB ID column is missing.")

    df = df.dropna(subset=["id"]).copy()

    df["id"] = pd.to_numeric(df["id"], errors="coerce")

    df = df.dropna(subset=["id"]).copy()

    df["id"] = df["id"].astype("int64")

    # ========================================================
    # REVIEW IDENTITY CONFLICTS
    # ========================================================

    review_records = []

    for tmdb_id, group in df.groupby("id", sort=False):

        identity_columns = [
            "title",
            "original_title",
            "tconst",
            "release_year",
            "normalized_language",
            "directors",
        ]

        conflicts = {}

        for column in identity_columns:
            if column not in group.columns:
                continue

            values = get_values(group[column])

            if len(values) > 1:
                conflicts[column] = values

        if conflicts:
            review_records.append({
                "tmdb_id": tmdb_id,
                "record_count": len(group),
                "conflicts": json.dumps(conflicts, ensure_ascii=False),
            })

    review_df = pd.DataFrame(review_records)

    review_df.to_csv(REVIEW_FILE, index=False)

    # ========================================================
    # CONSOLIDATE RECORDS
    # ========================================================

    consolidated_records = []

    for index, (tmdb_id, group) in enumerate(
        df.groupby("id", sort=False),
        start=1
    ):

        base = choose_best_record(group)

        record = base.to_dict()

        # Preserve alternate titles separately.
        record["alternate_titles"] = json.dumps(
            get_values(group["title"])
            + [
                title
                for title in get_values(group["original_title"])
                if title not in get_values(group["title"])
            ],
            ensure_ascii=False
        )

        # Preserve cast variations without exact duplicates.
        if "cast" in group.columns:
            record["cast"] = merge_cast(group["cast"])

        # Preserve useful metadata from other rows.
        merge_columns = [
            "keywords",
            "production_companies",
            "production_countries",
            "spoken_languages",
            "tagline",
            "homepage",
            "backdrop_path",
            "poster_path",
        ]

        for column in merge_columns:

            if column not in group.columns:
                continue

            if is_missing(record.get(column)):
                values = get_values(group[column])

                if values:
                    record[column] = values[0]

        # Keep all observed source metadata variants for review.
        for column in ["directors", "writers", "tconst"]:

            if column in group.columns:
                values = get_values(group[column])

                if len(values) > 1:
                    record[f"{column}_conflict_values"] = json.dumps(
                        values,
                        ensure_ascii=False
                    )

        consolidated_records.append(record)

        if index % 50000 == 0:
            print("Consolidated TMDB IDs:", index)

    result = pd.DataFrame(consolidated_records)

    # ========================================================
    # SAVE
    # ========================================================

    result.to_csv(OUTPUT_FILE, index=False)

    audit = {
        "input_records": int(initial_count),
        "records_without_valid_tmdb_id": int(
            initial_count - len(df)
        ),
        "consolidated_records": int(len(result)),
        "duplicate_records_removed_by_grouping": int(
            len(df) - len(result)
        ),
        "repeated_tmdb_identity_conflict_groups": int(
            len(review_df)
        ),
        "unique_tmdb_ids": int(result["id"].nunique()),
        "output_file": str(OUTPUT_FILE),
        "review_file": str(REVIEW_FILE),
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as file:
        json.dump(audit, file, indent=4, ensure_ascii=False)

    print("\n========== CONSOLIDATION COMPLETE ==========")

    for key, value in audit.items():
        print(f"{key}: {value}")

    print("\nSaved consolidated dataset:", OUTPUT_FILE)
    print("Saved review file:", REVIEW_FILE)
    print("Saved audit report:", AUDIT_FILE)


if __name__ == "__main__":
    main()
