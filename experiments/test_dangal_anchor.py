import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import SessionLocal
from app.models import Movie
from app.services.retrieval_service import retrieve_similar_movies
from app.ml.tfidf_engine import TfidfMovieIndex
from app.ml.knn_engine import KnnMovieIndex
from app.ml.hybrid_recommender import HybridMovieRecommender


logging.basicConfig(level=logging.INFO)

REFERENCE_TITLE = "Dangal"
RESULT_LIMIT = 20
CANDIDATE_LIMIT = 100


def main():
    db = SessionLocal()

    try:
        reference = (
            db.query(Movie)
            .filter(Movie.id == 17470)
            .first()
        )

        if reference is None:
            raise RuntimeError("Dangal was not found in PostgreSQL.")

        reference_id = reference.id
        reference_title = reference.title
        reference_embedding = list(reference.embedding) if reference.embedding is not None else []

        print("\nREFERENCE MOVIE")
        print(f"Title: {reference_title}")
        print(f"ID: {reference_id}")
        print(f"Embedding dimensions: {len(reference_embedding)}")

        if len(reference_embedding) != 384:
            raise RuntimeError("Dangal embedding is missing or invalid.")

    finally:
        db.close()

    semantic_candidates = retrieve_similar_movies(
        query_embedding=reference_embedding,
        limit=CANDIDATE_LIMIT,
        exclude_movie_ids=[reference_id],
        exclude_movie_titles=[reference_title],
    )

    print(f"\nPGVECTOR CANDIDATES: {len(semantic_candidates)}")

    if not semantic_candidates:
        raise RuntimeError("No semantic candidates were retrieved.")

    candidate_ids = {
        candidate.id
        for candidate in semantic_candidates
        if candidate.id is not None
    }

    db = SessionLocal()

    try:
        candidate_movies = (
            db.query(Movie)
            .filter(Movie.id.in_(candidate_ids | {reference_id}))
            .options()
            .all()
        )
    finally:
        db.close()

    movies_by_id = {movie.id: movie for movie in candidate_movies}

    if reference_id not in movies_by_id:
        raise RuntimeError("Dangal was not loaded into the experiment index.")

    index_movies = [movies_by_id[reference_id]]

    for candidate in semantic_candidates:
        movie_id = candidate.id
        if movie_id in movies_by_id:
            index_movies.append(movies_by_id[movie_id])

    print(f"EXPERIMENT INDEX MOVIES: {len(index_movies)}")

    tfidf_index = TfidfMovieIndex().fit(index_movies)
    knn_index = KnnMovieIndex().fit(
        tfidf_index.movies,
        tfidf_index.matrix,
    )

    experiment_engine = HybridMovieRecommender(
        tfidf_index=tfidf_index,
        knn_index=knn_index,
    )

    results = experiment_engine.recommend(
        query=(
            "emotional depth family relationships "
            "inspiring story personal growth"
        ),
        limit=RESULT_LIMIT,
        semantic_results=semantic_candidates,
        exclude_ids=[reference_id],
        reference_movie_id=reference_id,
        return_all_candidates=True,
    )

    print("\nDANGAL ANCHOR RESULTS")
    print("=" * 90)

    for position, item in enumerate(results[:RESULT_LIMIT], start=1):
        movie = item["movie"]

        print(
            f"{position:02d}. "
            f"{getattr(movie, 'title', 'Unknown')} "
            f"({getattr(movie, 'release_year', 'N/A')})"
        )
        print(
            "    "
            f"Hybrid: {item['hybrid_score']:.4f} | "
            f"TF-IDF: {item['tfidf_score']:.4f} | "
            f"KNN: {item['knn_score']:.4f} | "
            f"Semantic: {item['semantic_score']:.4f}"
        )

    print("\nEXPERIMENT SUMMARY")
    print(f"Reference: {reference_title} (ID {reference_id})")
    print(f"Semantic candidates: {len(semantic_candidates)}")
    print(f"Indexed movies: {len(index_movies)}")
    print(f"Results returned: {len(results)}")
    print("Production pipeline modified: NO")
    print("Shared hybrid index modified: NO")


if __name__ == "__main__":
    main()
