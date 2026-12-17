
import pandas as pd

matches = pd.read_csv(
    "datasets/processed/existing_movie_matches.csv"
)

new_movies = pd.read_csv(
    "datasets/processed/tmdb_movies_normalized.csv",
    usecols=[
        "id",
        "title",
        "original_title",
        "release_year",
        "original_language",
        "overview",
        "directors",
        "tconst"
    ],
    low_memory=False
)

conflict_ids = (
    matches.groupby("existing_movie_id")["new_tmdb_id"]
    .nunique()
)

conflict_ids = conflict_ids[
    conflict_ids > 1
].index

conflicts = matches[
    matches["existing_movie_id"].isin(conflict_ids)
]

review = conflicts.merge(
    new_movies,
    left_on="new_tmdb_id",
    right_on="id",
    how="left",
    suffixes=("_existing", "_new")
)

columns = [
    "existing_movie_id",
    "existing_title",
    "existing_year",
    "new_tmdb_id",
    "new_title",
    "original_title",
    "release_year",
    "original_language",
    "directors",
    "tconst",
    "overview"
]

review[columns].to_csv(
    "datasets/processed/detailed_movie_conflict_review.csv",
    index=False
)

print("========== DETAILED CONFLICT REVIEW ==========")
print("Records:", len(review))
print("\nFirst 15 records:")

print(
    review[columns].head(15).to_string(index=False)
)

print(
    "\nSaved: datasets/processed/detailed_movie_conflict_review.csv"
)
