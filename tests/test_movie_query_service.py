from types import SimpleNamespace

import pytest

from app.services import movie_query_service as service


class FakeQuery:
    def __init__(self, results):
        self.results = results
        self.offset_value = 0
        self.position = 0
        self.limit_value = None
        self.calls = []

    def filter(self, *conditions):
        self.calls.append(("filter", conditions))
        return self

    def order_by(self, *expressions):
        self.calls.append(("order_by", expressions))
        return self

    def offset(self, value):
        self.offset_value = value
        self.calls.append(("offset", value))
        return self

    def limit(self, value):
        self.limit_value = value
        self.calls.append(("limit", value))
        return self

    def all(self):
        start = self.position
        end = start + self.limit_value
        self.position = end
        return self.results[start:end]


class FakeDB:
    def __init__(self, results):
        self.query_object = FakeQuery(results)

    def query(self, *entities):
        return self.query_object


def make_movie(movie_id, genres=None, rating=5.0):
    return SimpleNamespace(
        id=movie_id,
        title=f"Movie {movie_id}",
        original_title=f"Movie {movie_id}",
        overview="Test overview",
        storyline=None,
        tagline=None,
        language="en",
        original_language="en",
        genres=genres,
        keywords=[],
        primary_emotions=[],
        secondary_emotions=[],
        emotional_experiences=[],
        mood_tags=[],
        themes=[],
        streaming_providers=[],
        release_year=2020,
        runtime=120,
        rating=rating,
        vote_count=100,
        popularity=10.0,
        emotional_intensity=None,
        emotional_tone=None,
        content_rating=None,
        ending_type=None,
        is_happy_ending=None,
        streaming_region=None,
        data_source="tmdb",
    )


def test_query_movies_finds_match_beyond_old_6064_limit(monkeypatch):
    movies = [
        make_movie(i, genres=["Drama"])
        for i in range(1, 6201)
    ]

    # Only the final movie matches the requested genre.
    movies[-1].genres = ["Comedy"]

    monkeypatch.setattr(
        service,
        "apply_list_filters",
        lambda batch, filters: [
            movie
            for movie in batch
            if movie.genres == ["Comedy"]
        ],
    )

    result = service.query_movies(
        db=FakeDB(movies),
        filters={"genres": ["Comedy"]},
        limit=1,
    )

    assert result["success"] is True
    assert result["total_results"] == 1
    assert result["movies"][0]["id"] == 6200
    assert result["total_candidates"] == 6200


def test_query_movies_returns_empty_when_no_matches(monkeypatch):
    movies = [
        make_movie(i, genres=["Drama"])
        for i in range(1, 151)
    ]

    monkeypatch.setattr(
        service,
        "apply_list_filters",
        lambda batch, filters: [],
    )

    result = service.query_movies(
        db=FakeDB(movies),
        filters={"genres": ["Comedy"]},
        limit=5,
    )

    assert result["success"] is True
    assert result["total_results"] == 0
    assert result["movies"] == []
    assert result["total_candidates"] == 150


def test_query_movies_stops_after_enough_matches(monkeypatch):
    movies = [
        make_movie(i, genres=["Comedy"])
        for i in range(1, 501)
    ]

    monkeypatch.setattr(
        service,
        "apply_list_filters",
        lambda batch, filters: batch,
    )

    fake_db = FakeDB(movies)

    result = service.query_movies(
        db=fake_db,
        filters={"genres": ["Comedy"]},
        limit=5,
    )

    assert result["total_results"] == 5
    assert result["total_candidates"] == 100

    offsets = [
        value
        for name, value in fake_db.query_object.calls
        if name == "offset"
    ]
    assert offsets == []


def test_query_movies_rejects_missing_database():
    with pytest.raises(ValueError):
        service.query_movies(db=None)


@pytest.mark.parametrize("limit", [0, 101])
def test_query_movies_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        service.query_movies(
            db=FakeDB([]),
            limit=limit,
        )


def test_query_movies_rejects_invalid_sort_order():
    with pytest.raises(ValueError):
        service.query_movies(
            db=FakeDB([]),
            sort_order="random",
        )


def test_query_movies_rejects_invalid_sort_field():
    with pytest.raises(ValueError):
        service.query_movies(
            db=FakeDB([]),
            sort_by="unknown_field",
        )


from sqlalchemy.dialects import postgresql


def compile_cursor_condition(condition):
    return str(
        condition.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )


def test_keyset_condition_descending_handles_nulls_and_ties():
    condition = service._build_keyset_condition(
        service.Movie.rating,
        "desc",
        8.5,
        1200,
    )

    sql = compile_cursor_condition(condition)

    assert "movies.rating < 8.5" in sql
    assert "movies.rating IS NULL" in sql
    assert "movies.rating = 8.5" in sql
    assert "movies.id > 1200" in sql


def test_keyset_condition_ascending_handles_nulls_and_ties():
    condition = service._build_keyset_condition(
        service.Movie.release_year,
        "asc",
        2020,
        1200,
    )

    sql = compile_cursor_condition(condition)

    assert "movies.release_year > 2020" in sql
    assert "movies.release_year IS NULL" in sql
    assert "movies.release_year = 2020" in sql
    assert "movies.id > 1200" in sql


def test_keyset_condition_descending_after_null_cursor():
    condition = service._build_keyset_condition(
        service.Movie.rating,
        "desc",
        None,
        1200,
    )

    sql = compile_cursor_condition(condition)

    assert "movies.rating IS NULL" in sql
    assert "movies.id > 1200" in sql
    assert "movies.rating <" not in sql


def test_keyset_condition_ascending_after_null_cursor():
    condition = service._build_keyset_condition(
        service.Movie.release_year,
        "asc",
        None,
        1200,
    )

    sql = compile_cursor_condition(condition)

    assert "movies.release_year IS NULL" in sql
    assert "movies.id > 1200" in sql
    assert "movies.release_year >" not in sql


@pytest.mark.parametrize(
    "database_genres, requested_genres, expected",
    [
        (["Adventure Family Fantasy"], ["Fantasy"], True),
        (["Action Drama Romance"], ["Action", "Romance"], True),
        (["Action Drama"], ["Action", "Romance"], False),
        (["Science Fiction Thriller"], ["Sci-Fi"], True),
        (["Horror Thriller"], ["Comedy"], False),
    ],
)
def test_genre_matching(database_genres, requested_genres, expected):
    movie = make_movie(999, genres=database_genres)

    result = service.matches_list_filter(
        movie,
        "genres",
        requested_genres,
    )

    assert result is expected
