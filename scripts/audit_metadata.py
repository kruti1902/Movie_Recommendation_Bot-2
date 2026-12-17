import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import text
from app.db import SessionLocal

TEXT_FIELDS = [
    "title", "original_title", "language", "original_language",
    "overview", "storyline", "tagline", "content_rating",
    "emotional_tone", "ending_type", "streaming_region", "data_source"
]

JSON_FIELDS = [
    "genres", "keywords", "primary_emotions", "secondary_emotions",
    "emotional_experiences", "mood_tags", "themes", "streaming_providers"
]

OTHER_FIELDS = [
    "release_year", "runtime", "emotional_intensity", "is_happy_ending",
    "rating", "vote_count", "popularity", "tmdb_id", "poster_path",
    "backdrop_path", "streaming_checked_at", "embedding"
]

db = SessionLocal()

try:
    total = db.execute(
        text("SELECT COUNT(*) FROM movies")
    ).scalar_one()

    print("\n========== FEELFLIX METADATA AUDIT ==========")
    print(f"TOTAL MOVIES: {total:,}")

    for field in TEXT_FIELDS:
        query = text(f"""
            SELECT COUNT(*)
            FROM movies
            WHERE {field} IS NOT NULL
              AND TRIM({field}) <> ''
        """)
        count = db.execute(query).scalar_one()
        print(f"{field:25} {count:>10,} populated | {total-count:>10,} missing")

    for field in JSON_FIELDS:
        query = text(f"""
            SELECT COUNT(*)
            FROM movies
            WHERE {field} IS NOT NULL
              AND {field}::text NOT IN ('null', '{{}}', '[]', '""')
        """)
        count = db.execute(query).scalar_one()
        print(f"{field:25} {count:>10,} populated | {total-count:>10,} missing")

    for field in OTHER_FIELDS:
        if field in ("poster_path", "backdrop_path"):
            condition = f"{field} IS NOT NULL AND TRIM({field}) <> ''"
        else:
            condition = f"{field} IS NOT NULL"

        count = db.execute(
            text(f"SELECT COUNT(*) FROM movies WHERE {condition}")
        ).scalar_one()

        print(f"{field:25} {count:>10,} populated | {total-count:>10,} missing")

    print("\n========== VALUE VALIDATION ==========")

    checks = {
        "Invalid rating (<0 or >10)": """
            rating IS NOT NULL AND (rating < 0 OR rating > 10)
        """,
        "Invalid runtime (<=0 or >600)": """
            runtime IS NOT NULL AND (runtime <= 0 OR runtime > 600)
        """,
        "Negative vote count": """
            vote_count IS NOT NULL AND vote_count < 0
        """,
        "Invalid emotional intensity (<0 or >5)": """
            emotional_intensity IS NOT NULL
            AND (emotional_intensity < 0 OR emotional_intensity > 5)
        """,
        "Suspicious release year (<1888 or >2035)": """
            release_year IS NOT NULL
            AND (release_year < 1888 OR release_year > 2035)
        """,
        "Blank movie titles": """
            title IS NULL OR TRIM(title) = ''
        """,
        "Happy-ending flag without ending type": """
            is_happy_ending IS NOT NULL
            AND (ending_type IS NULL OR TRIM(ending_type) = '')
        """,
    }

    for label, condition in checks.items():
        count = db.execute(
            text(f"SELECT COUNT(*) FROM movies WHERE {condition}")
        ).scalar_one()
        print(f"{label}: {count:,}")

    print("\n========== ENDING METADATA ==========")

    result = db.execute(text("""
        SELECT
            COUNT(*) FILTER (WHERE ending_type IS NOT NULL) AS known_types,
            COUNT(*) FILTER (WHERE is_happy_ending IS NOT NULL) AS known_flags,
            COUNT(*) FILTER (WHERE is_happy_ending IS TRUE) AS happy,
            COUNT(*) FILTER (WHERE is_happy_ending IS FALSE) AS not_happy
        FROM movies
    """)).one()

    print(f"Known ending types: {result.known_types:,}")
    print(f"Known ending flags: {result.known_flags:,}")
    print(f"Happy endings: {result.happy:,}")
    print(f"Non-happy endings: {result.not_happy:,}")

    print("\n========== DATA SOURCE DISTRIBUTION ==========")

    sources = db.execute(text("""
        SELECT COALESCE(data_source, '[missing]'), COUNT(*)
        FROM movies
        GROUP BY data_source
        ORDER BY COUNT(*) DESC
    """)).all()

    for source, count in sources:
        print(f"{source}: {count:,}")

    print("\n========== AUDIT COMPLETED ==========")
    print("READ-ONLY: No movie records were changed.")

except Exception as error:
    print("\nAUDIT FAILED:", error)
    raise

finally:
    db.close()
