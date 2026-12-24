
"""
FeelFlix - Hybrid Movie Recommendation Engine

Combines:
1. TF-IDF retrieval
2. K-Nearest Neighbours retrieval
3. Existing semantic retrieval results

Supports SQLAlchemy Movie objects and dictionaries.
"""

import logging
import math
import time
from collections.abc import Mapping
from numbers import Real

import numpy as np

from app.ml.tfidf_engine import TfidfMovieIndex, flatten_value
from app.ml.knn_engine import KnnMovieIndex


logger = logging.getLogger(__name__)


DEFAULT_WEIGHTS = {
    "tfidf": 0.35,
    "knn": 0.25,
    "semantic": 0.40,
}

SCORE_FIELDS = {
    "tfidf": "tfidf_score",
    "knn": "knn_score",
    "semantic": "semantic_score",
}


# --------------------------------------------------
# MOVIE FIELD ACCESS
# --------------------------------------------------

def get_movie_value(movie, field):
    """Read a field from a dictionary or ORM object."""

    if isinstance(movie, Mapping):
        return movie.get(field)

    return getattr(movie, field, None)


def get_movie_key(movie):
    """Generate a stable identity for a movie."""

    movie_id = get_movie_value(movie, "id")

    if movie_id is not None:
        try:
            hash(movie_id)
            return ("id", movie_id)
        except TypeError:
            pass

    title = get_movie_value(movie, "title")
    year = get_movie_value(movie, "release_year")

    return (
        "title",
        str(title or "").strip().casefold(),
        year,
    )


# --------------------------------------------------
# SCORE NORMALIZATION
# --------------------------------------------------

def normalize_score(score):
    """Convert a score into a finite value between 0 and 1."""

    if isinstance(score, bool):
        return 0.0

    try:
        score = float(score)
    except (TypeError, ValueError, OverflowError):
        return 0.0

    if not math.isfinite(score):
        return 0.0

    return max(0.0, min(1.0, score))


def _is_valid_weight(weight):
    return (
        not isinstance(weight, bool)
        and isinstance(weight, Real)
        and math.isfinite(weight)
        and weight >= 0
    )


def _has_nonzero_vector(vector):
    """Check whether a sparse or dense query vector has content."""

    if vector is None:
        return False

    nnz = getattr(vector, "nnz", None)

    if nnz is not None:
        return nnz > 0

    try:
        return bool(np.any(vector))
    except (TypeError, ValueError):
        return False


# --------------------------------------------------
# HYBRID RECOMMENDER
# --------------------------------------------------

class HybridMovieRecommender:
    """Combine TF-IDF, KNN and semantic retrieval."""

    def __init__(
        self,
        tfidf_index=None,
        knn_index=None,
        weights=None,
    ):
        self.tfidf_index = tfidf_index
        self.knn_index = knn_index

        if weights is None:
            self.weights = DEFAULT_WEIGHTS.copy()

        elif not isinstance(weights, Mapping):
            raise ValueError("Weights must be a mapping.")

        else:
            self.weights = dict(weights)

        self._validate_weights()
        self._movie_index_by_id = self._build_movie_index()

    def _build_movie_index(self):
        """Map database movie IDs to their TF-IDF matrix positions."""
        if self.tfidf_index is None:
            return {}

        return {
            movie_id: index
            for index, movie in enumerate(self.tfidf_index.movies)
            if (movie_id := get_movie_value(movie, "id")) is not None
        }

    # --------------------------------------------------
    # VALIDATE WEIGHTS
    # --------------------------------------------------

    def _validate_weights(self):
        expected = set(SCORE_FIELDS)

        if set(self.weights) != expected:
            raise ValueError(
                "Weights must contain exactly: tfidf, knn and semantic."
            )

        for name, weight in self.weights.items():
            if not _is_valid_weight(weight):
                raise ValueError(
                    f"Invalid weight for {name}: {weight!r}"
                )

        try:
            total = math.fsum(self.weights.values())
        except (OverflowError, ValueError):
            raise ValueError("Weight total is invalid.")

        if not math.isfinite(total) or total <= 0:
            raise ValueError(
                "At least one weight must be positive."
            )

    # --------------------------------------------------
    # INDEX BUILDING
    # --------------------------------------------------

    def fit(self, movies):
        """Build TF-IDF and KNN indexes safely."""

        if movies is None:
            raise ValueError("Movies cannot be None.")

        try:
            movies = list(movies)
        except TypeError:
            raise ValueError("Movies must be iterable.")

        if not movies:
            raise ValueError(
                "Cannot build recommender without movies."
            )

        # Build temporary indexes first.
        new_tfidf_index = TfidfMovieIndex().fit(movies)

        new_knn_index = KnnMovieIndex().fit(
            new_tfidf_index.movies,
            new_tfidf_index.matrix,
        )

        # Replace current indexes only after successful fitting.
        self.tfidf_index = new_tfidf_index
        self.knn_index = new_knn_index
        self._movie_index_by_id = self._build_movie_index()

        logger.info(
            "Hybrid engine initialized with %s movies.",
            self.tfidf_index.get_movie_count(),
        )

        return self

    # --------------------------------------------------
    # CANDIDATE COLLECTION
    # --------------------------------------------------

    def _collect_candidates(
        self,
        query,
        limit,
        semantic_results=None,
    ):
        """Collect and deduplicate candidates from all three sources."""

        candidates = {}

        def add_candidate(movie, field, score):
            if movie is None:
                return

            key = get_movie_key(movie)

            if key not in candidates:
                candidates[key] = {
                    "movie": movie,
                    "tfidf_score": 0.0,
                    "knn_score": 0.0,
                    "semantic_score": 0.0,
                }

            candidates[key][field] = max(
                candidates[key][field],
                normalize_score(score),
            )

        # TF-IDF retrieval
        if self.tfidf_index is not None:
            tfidf_started = time.perf_counter()

            tfidf_results = self.tfidf_index.search(
                query,
                limit=limit,
            )

            logger.info(
                "hybrid_tfidf_search_ms=%.2f | results=%s",
                (time.perf_counter() - tfidf_started) * 1000,
                len(tfidf_results or []),
            )

            for result in tfidf_results or []:
                if not isinstance(result, Mapping):
                    continue

                movie = result.get("movie")
                if movie is None:
                    continue

                add_candidate(
                    movie,
                    "tfidf_score",
                    result.get("tfidf_score", result.get("score")),
                )

        # KNN retrieval
        if (
            self.tfidf_index is not None
            and self.knn_index is not None
        ):
            try:
                vectorizer = getattr(
                    self.tfidf_index,
                    "vectorizer",
                    None,
                )

                if vectorizer is not None:
                    query_vector = vectorizer.transform([query])
                elif hasattr(self.tfidf_index, "transform"):
                    query_vector = self.tfidf_index.transform(query)
                else:
                    query_vector = None

                if _has_nonzero_vector(query_vector):
                    knn_started = time.perf_counter()

                    knn_results = self.knn_index.search(
                        query_vector,
                        limit=limit,
                    )

                    logger.info(
                        "hybrid_knn_search_ms=%.2f | results=%s",
                        (time.perf_counter() - knn_started) * 1000,
                        len(knn_results or []),
                    )

                    for result in knn_results or []:
                        if not isinstance(result, Mapping):
                            continue

                        movie = result.get("movie")
                        if movie is None:
                            continue

                        score = result.get("knn_score")

                        if score is None:
                            score = result.get("score")

                        if score is None:
                            distance = result.get("cosine_distance")

                            if distance is None:
                                continue

                            try:
                                distance = float(distance)
                            except (TypeError, ValueError, OverflowError):
                                continue

                            if not math.isfinite(distance):
                                continue

                            score = 1.0 - distance

                        add_candidate(movie, "knn_score", score)

            except Exception:
                logger.exception("KNN candidate retrieval failed.")

        # Semantic retrieval
        if semantic_results is not None:
            if not isinstance(semantic_results, (list, tuple)):
                raise ValueError(
                    "semantic_results must be a list or tuple."
                )

            for result in semantic_results:
                if isinstance(result, Mapping):
                    movie = result.get("movie", result)

                    if movie is None:
                        continue

                    score = None

                    for field in (
                        "semantic_score",
                        "similarity_score",
                        "score",
                    ):
                        if result.get(field) is not None:
                            score = result[field]
                            break

                    if score is None:
                        distance = result.get(
                            "similarity_distance",
                            result.get(
                                "cosine_distance",
                                result.get("distance"),
                            ),
                        )

                        if distance is not None:
                            try:
                                distance = float(distance)
                            except (TypeError, ValueError, OverflowError):
                                continue

                            if not math.isfinite(distance):
                                continue

                            score = 1.0 - distance

                else:
                    movie = result
                    distance = getattr(
                        result,
                        "similarity_distance",
                        None,
                    )

                    if distance is None:
                        score = 0.0
                    else:
                        try:
                            distance = float(distance)
                        except (TypeError, ValueError, OverflowError):
                            continue

                        if not math.isfinite(distance):
                            continue

                        score = 1.0 - distance

                if movie is not None:
                    add_candidate(movie, "semantic_score", score)

        return list(candidates.values())

    def _score_candidates_against_reference(
        self,
        candidates,
        reference_movie_id,
    ):
        """Score similar movies using plot and theme text, not titles."""

        reference_index = self._movie_index_by_id.get(reference_movie_id)

        if reference_index is None:
            logger.warning(
                "Reference movie ID %s is missing from the TF-IDF index.",
                reference_movie_id,
            )
            return candidates

        vectorizer = getattr(self.tfidf_index, "vectorizer", None)

        if vectorizer is None or not hasattr(vectorizer, "transform"):
            logger.warning("TF-IDF vectorizer is unavailable for reference scoring.")
            return candidates

        reference_movie = self.tfidf_index.movies[reference_index]

        reference_fields = (
            ("overview", 2),
            ("storyline", 2),
            ("tagline", 1),
            ("genres", 2),
            ("themes", 2),
            ("emotional_experiences", 2),
            ("mood_tags", 2),
            ("emotional_tone", 1),
        )

        def build_reference_text(movie):
            parts = []

            for field, weight in reference_fields:
                value = flatten_value(
                    get_movie_value(movie, field)
                ).strip()

                if value:
                    parts.extend([value] * weight)

            return " ".join(parts)

        reference_text = build_reference_text(reference_movie)

        if not reference_text:
            logger.warning(
                "Reference movie %s has no plot or theme text.",
                reference_movie_id,
            )
            return candidates

        candidate_items = []
        documents = [reference_text]

        for item in candidates:
            # Do not retain global title-query scores in similar-movie mode.
            item["tfidf_score"] = 0.0
            item["knn_score"] = 0.0

            candidate_text = build_reference_text(item.get("movie"))

            if candidate_text:
                candidate_items.append(item)
                documents.append(candidate_text)

        if not candidate_items:
            logger.info("No candidates have plot or theme text.")
            return candidates

        vectors = vectorizer.transform(documents)
        similarities = (
            vectors[0:1] @ vectors[1:].T
        ).toarray().ravel()

        for item, similarity in zip(candidate_items, similarities):
            score = normalize_score(similarity)
            item["tfidf_score"] = score
            item["knn_score"] = score

        logger.info(
            "Plot and theme similarity calculated for %s candidates.",
            len(candidate_items),
        )

        return candidates

    def _calculate_hybrid_scores(self, candidates):
        """Calculate weighted scores using each movie's available sources."""

        for item in candidates:
            available_sources = [
                name
                for name, field in SCORE_FIELDS.items()
                if self.weights[name] > 0
                and normalize_score(item.get(field)) > 0
            ]

            total_weight = math.fsum(
                self.weights[name]
                for name in available_sources
            )

            if total_weight <= 0:
                item["hybrid_score"] = 0.0
                continue

            weighted_score = math.fsum(
                normalize_score(item.get(SCORE_FIELDS[name]))
                * self.weights[name]
                for name in available_sources
            )

            item["hybrid_score"] = round(
                normalize_score(weighted_score / total_weight),
                6,
            )

        return candidates

    # --------------------------------------------------
    # RECOMMENDATIONS
    # --------------------------------------------------

    def recommend(
        self,
        query,
        limit=10,
        semantic_results=None,
        exclude_ids=None,
        reference_movie_id=None,
        return_all_candidates=False,
    ):
        """Generate ranked hybrid movie recommendations."""

        recommendation_started = time.perf_counter()

        if not isinstance(query, str) or not query.strip():
            return []

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError(
                "Limit must be a positive integer."
            )

        if (
            self.tfidf_index is None
            or self.knn_index is None
        ):
            raise RuntimeError(
                "Hybrid recommender has not been fitted."
            )

        if exclude_ids is None:
            excluded = set()

        else:
            try:
                excluded = set(exclude_ids)
            except TypeError:
                raise ValueError(
                    "exclude_ids must be an iterable of hashable IDs."
                )

        candidates = self._collect_candidates(
            query=query.strip(),
            limit=max(limit * 3, 20),
            semantic_results=semantic_results,
        )

        if not candidates:
            return []

        scoring_started = time.perf_counter()

        if reference_movie_id is not None:
            candidates = self._score_candidates_against_reference(
                candidates,
                reference_movie_id,
            )

        candidates = self._calculate_hybrid_scores(candidates)

        logger.info(
            "hybrid_score_calculation_ms=%.2f | candidates=%s",
            (time.perf_counter() - scoring_started) * 1000,
            len(candidates),
        )

        if excluded:
            candidates = [
                item
                for item in candidates
                if get_movie_value(item["movie"], "id") not in excluded
            ]

        candidates.sort(
            key=lambda item: (
                item.get("hybrid_score", 0.0),
                str(get_movie_value(item["movie"], "title") or "").casefold(),
            ),
            reverse=True,
        )

        results = [
            {
                "movie": item["movie"],
                "hybrid_score": item["hybrid_score"],
                "tfidf_score": item["tfidf_score"],
                "knn_score": item["knn_score"],
                "semantic_score": item["semantic_score"],
            }
            for item in (
                candidates if return_all_candidates
                else candidates[:limit]
            )
        ]

        logger.info(
            "hybrid_recommend_total_ms=%.2f | candidates=%s | returned=%s",
            (time.perf_counter() - recommendation_started) * 1000,
            len(candidates),
            len(results),
        )

        return results

    # --------------------------------------------------
    # INDEX STATISTICS
    # --------------------------------------------------

    def get_index_statistics(self):
        """Return index readiness and size information."""

        is_ready = (
            self.tfidf_index is not None
            and self.knn_index is not None
            and self.knn_index.is_ready()
        )

        return {
            "is_ready": is_ready,
            "movie_count": (
                self.tfidf_index.get_movie_count()
                if self.tfidf_index is not None
                else 0
            ),
            "feature_count": (
                self.tfidf_index.get_feature_count()
                if self.tfidf_index is not None
                else 0
            ),
            "weights": self.weights.copy(),
        }
