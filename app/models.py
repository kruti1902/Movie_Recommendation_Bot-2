
"""
FeelFlix - Database Models

This file defines the structure of movie records
stored in PostgreSQL.

Each movie contains:
1. Basic movie information
2. Genre and storyline
3. Emotional experiences
4. Mood and intensity tags
5. Movie embeddings for semantic RAG retrieval
6. TMDB metadata
"""

from datetime import datetime
from typing import Optional

from pgvector.sqlalchemy import Vector

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    JSON,
    Index,
)

from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.config import settings


# =====================================================
# 1. MOVIE DATABASE TABLE
# =====================================================

class Movie(Base):

    __tablename__ = "movies"

    # -------------------------------------------------
    # PRIMARY KEY
    # -------------------------------------------------

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    # -------------------------------------------------
    # BASIC MOVIE INFORMATION
    # -------------------------------------------------

    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )

    original_title: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )

    release_year: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        index=True,
    )

    language: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        index=True,
    )

    original_language: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    # -------------------------------------------------
    # MOVIE DESCRIPTION
    # -------------------------------------------------

    overview: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    storyline: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    tagline: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # -------------------------------------------------
    # GENRE AND MOVIE DETAILS
    # -------------------------------------------------

    genres: Mapped[Optional[list]] = mapped_column(
        JSON,
        nullable=True,
    )

    keywords: Mapped[Optional[list]] = mapped_column(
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

    # -------------------------------------------------
    # EMOTION ENGINE INFORMATION
    # -------------------------------------------------

    primary_emotions: Mapped[Optional[list]] = mapped_column(
        JSON,
        nullable=True,
    )

    secondary_emotions: Mapped[Optional[list]] = mapped_column(
        JSON,
        nullable=True,
    )

    emotional_experiences: Mapped[Optional[list]] = mapped_column(
        JSON,
        nullable=True,
    )

    mood_tags: Mapped[Optional[list]] = mapped_column(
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

    # -------------------------------------------------
    # STORY AND ENDING PREFERENCES
    # -------------------------------------------------

    themes: Mapped[Optional[list]] = mapped_column(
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

    # -------------------------------------------------
    # MOVIE RATINGS AND POPULARITY
    # -------------------------------------------------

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

    # -------------------------------------------------
    # TMDB INFORMATION
    # -------------------------------------------------

    tmdb_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        unique=True,
        nullable=True,
        index=True,
    )

    poster_path: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    backdrop_path: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # -------------------------------------------------
    # STREAMING INFORMATION
    # -------------------------------------------------

    streaming_providers: Mapped[Optional[list]] = mapped_column(
        JSON,
        nullable=True,
    )

    streaming_region: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    streaming_checked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime,
        nullable=True,
    )

    # -------------------------------------------------
    # RAG EMBEDDING
    # -------------------------------------------------

    embedding: Mapped[Optional[list]] = mapped_column(
        Vector(settings.EMBEDDING_DIMENSION),
        nullable=True,
    )

    # -------------------------------------------------
    # DATA SOURCE AND TIMESTAMPS
    # -------------------------------------------------

    data_source: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    # -------------------------------------------------
    # TABLE INDEXES
    # -------------------------------------------------

    __table_args__ = (
        Index("ix_movies_language_year", "language", "release_year"),
        Index("ix_movies_rating", "rating"),
    )

    def __repr__(self):
        return (
            f"<Movie(id={self.id}, "
            f"title='{self.title}', "
            f"year={self.release_year})>"
        )
