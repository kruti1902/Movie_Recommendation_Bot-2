
"""
FeelFlix - TF-IDF Movie Retrieval Engine

Builds searchable TF-IDF representations of movies
using titles, descriptions, genres, keywords,
themes and emotional metadata.
"""

import logging
from collections.abc import Mapping

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TEXT_FIELDS = {
    "title": 3,
    "original_title": 2,
    "overview": 2,
    "storyline": 2,
    "tagline": 1,
    "genres": 2,
    "keywords": 2,
    "themes": 2,
    "primary_emotions": 1,
    "secondary_emotions": 1,
    "emotional_experiences": 2,
    "mood_tags": 2,
    "emotional_tone": 1,
    "ending_type": 1,
}


# --------------------------------------------------
# GENERIC FIELD ACCESS
# --------------------------------------------------

def get_value(movie, field):
    """Read a field from a dictionary or SQLAlchemy object."""

    if isinstance(movie, Mapping):
        return movie.get(field)

    return getattr(movie, field, None)


def flatten_value(value):
    """Convert nested JSON, lists and values into searchable text."""

    if value is None:
        return ""

    if isinstance(value, Mapping):
        return " ".join(
            flatten_value(item)
            for item in value.values()
        )

    if isinstance(value, (list, tuple, set)):
        return " ".join(
            flatten_value(item)
            for item in value
        )

    if isinstance(value, bool):
        return str(value).lower()

    return str(value)


# --------------------------------------------------
# MOVIE DOCUMENT CREATION
# --------------------------------------------------

def build_movie_document(movie):
    """Create a weighted searchable document for one movie."""

    parts = []

    for field, weight in TEXT_FIELDS.items():
        value = get_value(movie, field)
        text = flatten_value(value).strip()

        if not text:
            continue

        parts.extend([text] * weight)

    return " ".join(parts)


# --------------------------------------------------
# TF-IDF INDEX
# --------------------------------------------------

class TfidfMovieIndex:
    """Build and search a TF-IDF index of movie records."""

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_df=0.98,
            max_features=100000,
            token_pattern=r"(?u)\b\w+\b",
        )

        self.movies = []
        self.matrix = None
        self.is_fitted = False

    def fit(self, movies):
        """Build the TF-IDF matrix from movie records."""

        movies = list(movies)

        if not movies:
            raise ValueError(
                "Cannot build TF-IDF index: movie list is empty."
            )

        documents = [
            build_movie_document(movie)
            for movie in movies
        ]

        valid_records = [
            (movie, document)
            for movie, document in zip(movies, documents)
            if document.strip()
        ]

        if not valid_records:
            raise ValueError("No searchable movie text was found.")

        valid_movies = [item[0] for item in valid_records]
        valid_documents = [item[1] for item in valid_records]

        # Fit locally first, so a failed refit does not
        # destroy the existing working index.
        new_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_df=0.98,
            max_features=100000,
            token_pattern=r"(?u)\b\w+\b",
        )

        new_matrix = new_vectorizer.fit_transform(valid_documents)

        self.vectorizer = new_vectorizer
        self.movies = valid_movies
        self.matrix = new_matrix
        self.is_fitted = True

        logger.info(
            "TF-IDF index built successfully for %s movies.",
            len(self.movies),
        )

        return self

    def search(self, query, limit=20, min_score=0.0):
        """
        Find movies matching a natural-language query
        using sparse cosine similarity.
        """

        if not self.is_fitted or self.matrix is None:
            raise RuntimeError(
                "TF-IDF index has not been fitted."
            )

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
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not 0.0 <= min_score <= 1.0
        ):
            raise ValueError(
                "min_score must be a number between 0 and 1."
            )

        query_vector = self.vectorizer.transform(
            [query.strip()]
        )

        if query_vector.nnz == 0:
            return []

        # Sparse dot product equals cosine similarity
        # because TF-IDF vectors are L2-normalized.
        similarities = (
            query_vector @ self.matrix.T
        ).tocsr()

        candidate_indices = similarities.indices
        candidate_scores = similarities.data

        if len(candidate_scores) == 0:
            return []

        candidate_count = min(
            limit,
            len(candidate_scores),
        )

        if candidate_count < len(candidate_scores):
            selected = np.argpartition(
                candidate_scores,
                -candidate_count,
            )[-candidate_count:]
        else:
            selected = np.arange(len(candidate_scores))

        ranked_positions = selected[
            np.argsort(candidate_scores[selected])[::-1]
        ]

        results = []

        for position in ranked_positions:
            score = float(candidate_scores[position])

            if score < min_score:
                continue

            movie_index = int(candidate_indices[position])

            results.append({
                "movie": self.movies[movie_index],
                "tfidf_score": score,
            })

        return results

    def transform(self, text):
        """Convert non-empty text into its TF-IDF feature vector."""

        if not self.is_fitted:
            raise RuntimeError(
                "TF-IDF index has not been fitted."
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Text must be a non-empty string."
            )

        return self.vectorizer.transform([text.strip()])

    def get_feature_count(self):
        """Return the number of learned vocabulary features."""

        if not self.is_fitted:
            return 0

        return len(self.vectorizer.vocabulary_)

    def get_movie_count(self):
        """Return the number of indexed movies."""

        return len(self.movies)


# --------------------------------------------------
# CONVENIENCE FUNCTION
# --------------------------------------------------

def build_tfidf_index(movies):
    """Create and return a fitted TF-IDF movie index."""

    return TfidfMovieIndex().fit(movies)
