
"""
FeelFlix - Database Models

Defines the Movie model used by the FeelFlix application.

Uses SQLAlchemy ORM and PostgreSQL pgvector
for storing and retrieving movie embeddings.
"""

from datetime import datetime
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    JSON,
    Index,
    func,
)

from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.config import settings


# --------------------------------------------------
# MOVIE MODEL
# --------------------------------------------------

class Movie(Base):
    """
    Movie database model.

    Stores movie information, emotional metadata,
    recommendation attributes and vector embeddings.
    """

    __tablename__ = "movies"

    # --------------------------------------------------
    # PRIMARY KEY
    # --------------------------------------------------

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True,
    )

    # --------------------------------------------------
    # BASIC MOVIE INFORMATION
    # --------------------------------------------------

    title: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
        index=True,
    )

    original_title: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    release_year: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    language: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    original_language: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    # --------------------------------------------------
    # MOVIE DESCRIPTION
    # --------------------------------------------------

    overview: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    storyline: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    tagline: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    # --------------------------------------------------
    # GENRES AND KEYWORDS
    # --------------------------------------------------

    genres: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    keywords: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    runtime: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    content_rating: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    content_safety_metadata: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )

    # --------------------------------------------------
    # EMOTIONAL METADATA
    # --------------------------------------------------

    primary_emotions: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    secondary_emotions: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    emotional_experiences: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    mood_tags: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    emotional_intensity: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )

    emotional_tone: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    # --------------------------------------------------
    # THEMES AND ENDING INFORMATION
    # --------------------------------------------------

    themes: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    ending_type: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    is_happy_ending: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )

    # --------------------------------------------------
    # RATINGS AND POPULARITY
    # --------------------------------------------------

    rating: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )

    vote_count: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    popularity: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )

    # --------------------------------------------------
    # EXTERNAL MOVIE IDENTIFIERS
    # --------------------------------------------------

    tmdb_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        unique=True,
    )

    # --------------------------------------------------
    # MOVIE IMAGES
    # --------------------------------------------------

    poster_path: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    backdrop_path: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # --------------------------------------------------
    # STREAMING INFORMATION
    # --------------------------------------------------

    streaming_providers: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
    )

    streaming_region: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
    )

    streaming_checked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # --------------------------------------------------
    # SENTENCE TRANSFORMER EMBEDDINGS
    # --------------------------------------------------

    embedding = mapped_column(
        Vector(settings.EMBEDDING_DIMENSION),
        nullable=True,
    )

    # --------------------------------------------------
    # DATA SOURCE
    # --------------------------------------------------

    data_source: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    # --------------------------------------------------
    # TIMESTAMPS
    # --------------------------------------------------

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    # --------------------------------------------------
    # DATABASE INDEXES
    # --------------------------------------------------

    __table_args__ = (
        Index(
            "idx_movies_language_year",
            "language",
            "release_year",
        ),
        Index(
            "idx_movies_rating",
            "rating",
        ),
    )

    # --------------------------------------------------
    # REPRESENTATION
    # --------------------------------------------------

    def __repr__(self):
        return (
            f"<Movie("
            f"id={self.id}, "
            f"title='{self.title}', "
            f"year={self.release_year}"
            f")>"
        )
