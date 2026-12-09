
"""
FeelFlix - PostgreSQL Database Connection

This file manages:
1. PostgreSQL connection
2. SQLAlchemy engine
3. Database sessions
4. Database connection testing
"""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import (
    DeclarativeBase,
    sessionmaker,
)

from app.config import settings


# =====================================================
# 1. DATABASE ENGINE
# =====================================================

engine = create_engine(
    settings.DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
)


# =====================================================
# 2. DATABASE SESSION
# =====================================================

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


# =====================================================
# 3. BASE CLASS FOR DATABASE MODELS
# =====================================================

class Base(DeclarativeBase):
    pass


# =====================================================
# 4. GET DATABASE SESSION
# =====================================================

def get_db():
    """
    Creates a database session.

    FastAPI will use this function whenever
    an API endpoint needs database access.
    """

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# =====================================================
# 5. TEST DATABASE CONNECTION
# =====================================================

def test_database_connection():
    """
    Checks whether PostgreSQL is connected.
    """

    try:
        with engine.connect() as connection:

            result = connection.execute(
                text(
                    "SELECT current_database(), current_user"
                )
            )

            database, user = result.fetchone()

            print("PostgreSQL connected successfully!")
            print(f"Database: {database}")
            print(f"User: {user}")

            return True

    except Exception as error:

        print("PostgreSQL connection failed!")
        print(f"Error: {error}")

        return False
