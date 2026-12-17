
"""
FeelFlix - Machine Learning Package

Contains the movie retrieval and recommendation algorithms:
- TF-IDF
- Cosine Similarity
- K-Nearest Neighbours
- Hybrid Recommendation Engine
"""

from app.ml.tfidf_engine import (
    TfidfMovieIndex,
    build_tfidf_index,
    build_movie_document,
)

from app.ml.similarity_engine import (
    calculate_cosine_similarity,
    calculate_similarity_matrix,
    normalize_similarity,
    rank_by_similarity,
)

from app.ml.knn_engine import (
    KnnMovieIndex,
)

from app.ml.hybrid_recommender import (
    HybridMovieRecommender,
)


__all__ = [
    "TfidfMovieIndex",
    "build_tfidf_index",
    "build_movie_document",
    "calculate_cosine_similarity",
    "calculate_similarity_matrix",
    "normalize_similarity",
    "rank_by_similarity",
    "KnnMovieIndex",
    "HybridMovieRecommender",
]
