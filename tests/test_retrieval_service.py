from types import SimpleNamespace

import pytest

from app.services.retrieval_service import (
    normalize_language,
    normalize_movie_title,
    get_movie_value,
    exclude_shown_movies,
    get_movie_identity,
    deduplicate_movies,
    get_candidate_limit,
    merge_movie_candidates,
    merge_content_safety_metadata,
    merge_movie_metadata,
)


@pytest.mark.parametrize(
    "language, expected",
    [
        ("Hindi", ("hi", "hindi")),
        ("hi", ("hi", "hindi")),
        ("English", ("en", "english")),
        ("en", ("en", "english")),
        ("Japanese", ("ja", "japanese")),
        ("French", ("fr", "french")),
        ("Unknown", ("unknown",)),
        ("", None),
        (None, None),
    ],
)
def test_normalize_language(language, expected):
    assert normalize_language(language) == expected


@pytest.mark.parametrize(
    "title, expected",
    [
        ("Bajirao Mastani", "bajirao mastani"),
        ("BAJIRAO MASTANI", "bajirao mastani"),
        ("Bajirao-Mastani", "bajirao mastani"),
        ("  The   Lunchbox! ", "the lunchbox"),
        ("Amélie", "amélie"),
        (None, ""),
        (123, ""),
    ],
)
def test_normalize_movie_title(title, expected):
    assert normalize_movie_title(title) == expected


def test_get_movie_value_supports_dictionary():
    movie = {"id": 1, "title": "Barfi!"}

    assert get_movie_value(movie, "title") == "Barfi!"


def test_get_movie_value_supports_object():
    movie = SimpleNamespace(id=1, title="Barfi!")

    assert get_movie_value(movie, "title") == "Barfi!"


def test_get_movie_value_returns_none_for_missing_field():
    assert get_movie_value({"id": 1}, "title") is None


def test_get_movie_identity_normalizes_language():
    movie = {
        "title": "Bajirao-Mastani",
        "release_year": 2015,
        "language": "Hindi",
    }

    assert get_movie_identity(movie) == (
        "bajirao mastani",
        2015,
        "hi",
    )


def test_get_movie_identity_uses_original_language():
    movie = {
        "title": "Parasite",
        "release_year": 2019,
        "original_language": "ko",
    }

    assert get_movie_identity(movie) == (
        "parasite",
        2019,
        "ko",
    )


def test_get_movie_identity_returns_none_for_missing_title():
    assert get_movie_identity({"release_year": 2020}) is None


def test_deduplicate_movies_removes_duplicate_titles():
    movies = [
        {
            "id": 1,
            "title": "Bajirao Mastani",
            "release_year": 2015,
            "language": "hi",
        },
        {
            "id": 2,
            "title": "BAJIRAO-MASTANI",
            "release_year": 2015,
            "language": "Hindi",
        },
    ]

    result = deduplicate_movies(movies)

    assert len(result) == 1
    assert result[0]["id"] == 1


def test_deduplicate_movies_preserves_different_languages():
    movies = [
        {
            "id": 1,
            "title": "The Movie",
            "release_year": 2020,
            "language": "hi",
        },
        {
            "id": 2,
            "title": "The Movie",
            "release_year": 2020,
            "language": "en",
        },
    ]

    assert len(deduplicate_movies(movies)) == 2


def test_deduplicate_movies_preserves_order():
    movies = [
        {"id": 1, "title": "Movie A", "release_year": 2020},
        {"id": 2, "title": "Movie B", "release_year": 2021},
        {"id": 3, "title": "Movie C", "release_year": 2022},
    ]

    result = deduplicate_movies(movies)

    assert [movie["id"] for movie in result] == [1, 2, 3]


# --------------------------------------------------
# DATABASE RETRIEVAL TESTS
# --------------------------------------------------

from app.services import retrieval_service as retrieval


class FakeQuery:
    def __init__(self, results):
        self.results = results
        self.calls = []
        self.offset_value = 0
        self.limit_value = None

    def filter(self, *conditions):
        self.calls.append(("filter", conditions))
        return self

    def add_columns(self, *columns):
        self.calls.append(("add_columns", columns))
        return self

    def order_by(self, *expressions):
        self.calls.append(("order_by", expressions))
        return self

    def offset(self, value):
        self.calls.append(("offset", value))
        self.offset_value = value
        return self

    def limit(self, value):
        self.calls.append(("limit", value))
        self.limit_value = value
        return self

    def all(self):
        start = self.offset_value
        end = (
            start + self.limit_value
            if self.limit_value is not None
            else None
        )
        return self.results[start:end]


class FakeDB:
    def __init__(self, results):
        self.results = results
        self.query_object = FakeQuery(results)
        self.closed = False
        self.executed_statements = []

    def execute(self, statement):
        self.executed_statements.append(str(statement))
        return None

    def query(self, *entities):
        return self.query_object

    def close(self):
        self.closed = True


def install_fake_db(monkeypatch, fake_db):
    def fake_generator():
        yield fake_db

    monkeypatch.setattr(retrieval, "get_db", fake_generator)


def test_similar_retrieval_rejects_invalid_embedding_type():
    with pytest.raises(ValueError):
        retrieval.retrieve_similar_movies("invalid")


def test_similar_retrieval_rejects_wrong_embedding_dimension():
    with pytest.raises(ValueError):
        retrieval.retrieve_similar_movies([0.1] * 100)


@pytest.mark.parametrize("limit", [0, -1, 301])
def test_similar_retrieval_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        retrieval.retrieve_similar_movies([0.1] * 384, limit=limit)


def test_similar_retrieval_returns_movies_and_similarity(monkeypatch):
    movie = SimpleNamespace(
        id=1,
        title="Barfi!",
        release_year=2012,
        language="hi",
    )

    fake_db = FakeDB([(movie, 0.123)])
    install_fake_db(monkeypatch, fake_db)

    results = retrieval.retrieve_similar_movies(
        [0.1] * 384,
        limit=5,
        language="Hindi",
        min_year=2000,
        max_year=2020,
    )

    assert results == [movie]
    assert movie.similarity_distance == pytest.approx(0.123)
    assert any(
        "hnsw.iterative_scan = 'strict_order'" in statement
        for statement in fake_db.executed_statements
    )
    assert fake_db.closed is True


def test_similar_retrieval_applies_requested_limit(monkeypatch):
    fake_db = FakeDB([])
    install_fake_db(monkeypatch, fake_db)

    retrieval.retrieve_similar_movies(
        [0.1] * 384,
        limit=7,
    )

    assert ("limit", 7) in fake_db.query_object.calls


def test_similar_retrieval_closes_session_when_query_fails(monkeypatch):
    fake_db = FakeDB([])

    def raise_error():
        raise RuntimeError("Database query failed")

    fake_db.query_object.all = raise_error
    install_fake_db(monkeypatch, fake_db)

    with pytest.raises(RuntimeError):
        retrieval.retrieve_similar_movies([0.1] * 384)

    assert fake_db.closed is True


@pytest.mark.parametrize("limit", [0, -1, 301])
def test_metadata_retrieval_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        retrieval.retrieve_movies_by_metadata(limit=limit)


def test_metadata_retrieval_returns_filtered_movies(monkeypatch):
    movie = {
        "id": 1,
        "title": "Barfi!",
        "release_year": 2012,
        "language": "hi",
    }

    fake_db = FakeDB([movie])
    install_fake_db(monkeypatch, fake_db)

    monkeypatch.setattr(
        "app.services.movie_query_service.apply_list_filters",
        lambda candidates, filters: candidates,
    )

    results = retrieval.retrieve_movies_by_metadata(
        parsed_query={"genres": ["romance"]},
        limit=5,
        language="Hindi",
        min_year=2000,
        max_year=2020,
    )

    assert results == [movie]
    assert fake_db.closed is True


def test_metadata_retrieval_uses_batched_candidates(monkeypatch):
    fake_db = FakeDB([])
    install_fake_db(monkeypatch, fake_db)

    retrieval.retrieve_movies_by_metadata(limit=5)

    assert ("limit", 100) in fake_db.query_object.calls
    assert ("offset", 0) in fake_db.query_object.calls


def test_metadata_retrieval_closes_session_when_query_fails(monkeypatch):
    fake_db = FakeDB([])

    def raise_error():
        raise RuntimeError("Database query failed")

    fake_db.query_object.all = raise_error
    install_fake_db(monkeypatch, fake_db)

    with pytest.raises(RuntimeError):
        retrieval.retrieve_movies_by_metadata()

    assert fake_db.closed is True


# --------------------------------------------------
# HYBRID RETRIEVAL ORCHESTRATION TESTS
# --------------------------------------------------

def make_movie(movie_id, title, year=2020, language="en"):
    return SimpleNamespace(
        id=movie_id,
        title=title,
        release_year=year,
        language=language,
        original_language=language,
    )


class FakeHybridEngine:
    def __init__(self, results=None, fail_fit=False, fail_recommend=False):
        self.results = results or []
        self.fail_fit = fail_fit
        self.fail_recommend = fail_recommend
        self.fitted_movies = None
        self.excluded_ids = set()
        self.received_query = None

    def fit(self, movies):
        if self.fail_fit:
            raise RuntimeError("Hybrid fit failed")
        self.fitted_movies = list(movies)
        return self

    def recommend(
        self,
        query,
        limit,
        semantic_results,
        exclude_ids=None,
        return_all_candidates=False,
    ):
        self.received_query = query

        if self.fail_recommend:
            raise RuntimeError("Hybrid recommendation failed")

        self.excluded_ids = set(exclude_ids or [])

        return [
            result
            for result in self.results
            if get_movie_value(
                result.get("movie", result),
                "id",
            ) not in self.excluded_ids
        ]


def install_retrieval_mocks(
    monkeypatch,
    semantic_movies=None,
    metadata_movies=None,
    engine=None,
    embedding=None,
):
    semantic_movies = semantic_movies or []
    metadata_movies = metadata_movies or []
    engine = engine or FakeHybridEngine()

    monkeypatch.setattr(
        retrieval,
        "generate_query_embedding",
        lambda query, preferences: embedding,
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_similar_movies",
        lambda **kwargs: semantic_movies,
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_movies_by_metadata",
        lambda **kwargs: metadata_movies,
    )
    monkeypatch.setattr(
        retrieval,
        "HybridMovieRecommender",
        lambda: engine,
    )

    return engine


def test_orchestration_rejects_empty_query():
    with pytest.raises(ValueError):
        retrieval.retrieve_movies_for_query("   ")


def test_orchestration_rejects_invalid_query_type():
    with pytest.raises(ValueError):
        retrieval.retrieve_movies_for_query(None)


@pytest.mark.parametrize("limit", [0, -1, 301])
def test_orchestration_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        retrieval.retrieve_movies_for_query("romantic movies", limit=limit)


def test_orchestration_combines_semantic_and_metadata_results(monkeypatch):
    semantic = make_movie(1, "Barfi!")
    metadata = make_movie(2, "Dear Zindagi")

    engine = install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[semantic],
        metadata_movies=[metadata],
        embedding=[0.1] * 384,
    )

    results = retrieval.retrieve_movies_for_query(
        "feel good Hindi movies",
        parsed_query={"language": "Hindi"},
        limit=2,
    )

    assert len(results) == 2
    assert {movie.id for movie in results} == {1, 2}
    assert engine.fitted_movies == [semantic, metadata]


def test_orchestration_removes_duplicate_movies(monkeypatch):
    semantic = make_movie(1, "Barfi!")
    duplicate = make_movie(2, "BARFI!", language="english")

    install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[semantic],
        metadata_movies=[duplicate],
        embedding=[0.1] * 384,
    )

    results = retrieval.retrieve_movies_for_query(
        "Barfi movie",
        limit=5,
    )

    assert len(results) == 1
    assert results[0].id == 1


def test_orchestration_excludes_previously_shown_movies_before_hybrid_ranking(
    monkeypatch,
):
    previously_shown_by_id = make_movie(1, "Airlift")
    previously_shown_by_title = make_movie(2, "Dangal")
    fresh_semantic = make_movie(3, "Barfi!")
    fresh_metadata = make_movie(4, "Dear Zindagi")

    engine = install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[
            previously_shown_by_id,
            fresh_semantic,
        ],
        metadata_movies=[
            previously_shown_by_title,
            fresh_metadata,
        ],
        embedding=[0.1] * 384,
    )

    semantic_arguments = {}
    metadata_arguments = {}

    original_semantic = retrieval.retrieve_similar_movies
    original_metadata = retrieval.retrieve_movies_by_metadata

    def capture_semantic_arguments(**kwargs):
        semantic_arguments.update(kwargs)
        return [
            previously_shown_by_id,
            fresh_semantic,
        ]

    def capture_metadata_arguments(**kwargs):
        metadata_arguments.update(kwargs)
        return [
            previously_shown_by_title,
            fresh_metadata,
        ]

    monkeypatch.setattr(
        retrieval,
        "retrieve_similar_movies",
        capture_semantic_arguments,
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_movies_by_metadata",
        capture_metadata_arguments,
    )

    results = retrieval.retrieve_movies_for_query(
        "feel good movies",
        limit=5,
        exclude_movie_ids=[1],
        exclude_movie_titles=["DANGAL!"],
    )

    assert semantic_arguments["exclude_movie_ids"] == [1]
    assert semantic_arguments["exclude_movie_titles"] == ["DANGAL!"]

    assert metadata_arguments["exclude_movie_ids"] == [1]
    assert metadata_arguments["exclude_movie_titles"] == ["DANGAL!"]

    assert engine.fitted_movies == [
        fresh_semantic,
        fresh_metadata,
    ]

    assert engine.excluded_ids == {1}

    assert [movie.id for movie in results] == [3, 4]


def test_orchestration_continues_when_semantic_retrieval_fails(monkeypatch):
    metadata = make_movie(2, "Dear Zindagi")

    install_retrieval_mocks(
        monkeypatch,
        metadata_movies=[metadata],
        embedding=[0.1] * 384,
    )

    def fail_semantic(**kwargs):
        raise RuntimeError("Semantic retrieval failed")

    monkeypatch.setattr(
        retrieval,
        "retrieve_similar_movies",
        fail_semantic,
    )

    results = retrieval.retrieve_movies_for_query(
        "feel good movies",
        limit=5,
    )

    assert results == [metadata]


def test_orchestration_continues_when_metadata_retrieval_fails(monkeypatch):
    semantic = make_movie(1, "Barfi!")

    install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[semantic],
        embedding=[0.1] * 384,
    )

    def fail_metadata(**kwargs):
        raise RuntimeError("Metadata retrieval failed")

    monkeypatch.setattr(
        retrieval,
        "retrieve_movies_by_metadata",
        fail_metadata,
    )

    results = retrieval.retrieve_movies_for_query(
        "Barfi movie",
        limit=5,
    )

    assert results == [semantic]


def test_orchestration_uses_fallback_when_hybrid_fit_fails(monkeypatch):
    semantic = make_movie(1, "Barfi!")

    engine = FakeHybridEngine(fail_fit=True)

    install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[semantic],
        embedding=[0.1] * 384,
        engine=engine,
    )

    results = retrieval.retrieve_movies_for_query(
        "feel good movies",
        limit=5,
    )

    assert results == [semantic]


def test_orchestration_uses_fallback_when_hybrid_recommendation_fails(
    monkeypatch,
):
    semantic = make_movie(1, "Barfi!")

    engine = FakeHybridEngine(fail_recommend=True)

    install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[semantic],
        embedding=[0.1] * 384,
        engine=engine,
    )

    results = retrieval.retrieve_movies_for_query(
        "feel good movies",
        limit=5,
    )

    assert results == [semantic]


def test_orchestration_attaches_hybrid_scores(monkeypatch):
    movie = make_movie(1, "Barfi!")

    engine = FakeHybridEngine(
        results=[
            {
                "movie": movie,
                "hybrid_score": 0.91,
                "tfidf_score": 0.85,
                "knn_score": 0.88,
                "semantic_score": 0.95,
            }
        ]
    )

    install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[movie],
        embedding=[0.1] * 384,
        engine=engine,
    )

    results = retrieval.retrieve_movies_for_query(
        "feel good movies",
        limit=5,
    )

    assert results == [movie]
    assert movie.hybrid_score == pytest.approx(0.91)
    assert movie.tfidf_score == pytest.approx(0.85)
    assert movie.knn_score == pytest.approx(0.88)
    assert movie.semantic_score == pytest.approx(0.95)


def test_orchestration_returns_empty_when_no_candidates(monkeypatch):
    install_retrieval_mocks(
        monkeypatch,
        embedding=None,
    )

    results = retrieval.retrieve_movies_for_query(
        "unknown movie request",
        limit=5,
    )

    assert results == []



# --------------------------------------------------
# CANDIDATE POOL EXPANSION TESTS
# --------------------------------------------------

@pytest.mark.parametrize(
    "limit, expected",
    [
        (1, 20),
        (5, 20),
        (10, 20),
        (20, 40),
        (30, 60),
        (50, 100),
        (100, 200),
        (150, 300),
    ],
)
def test_get_candidate_limit(limit, expected):
    assert get_candidate_limit(limit) == expected


def test_merge_movie_candidates_combines_semantic_and_metadata():
    semantic = [
        SimpleNamespace(id=1, title="Barfi!", release_year=2012, language="hi"),
        SimpleNamespace(id=2, title="Queen", release_year=2014, language="hi"),
    ]

    metadata = [
        SimpleNamespace(id=2, title="Queen", release_year=2014, language="hi"),
        SimpleNamespace(id=3, title="Piku", release_year=2015, language="hi"),
    ]

    results = merge_movie_candidates(semantic, metadata, limit=10)

    assert [movie.id for movie in results] == [1, 2, 3]


def test_merge_movie_candidates_removes_duplicate_movie_identity():
    semantic = [
        SimpleNamespace(id=1, title="Barfi!", release_year=2012, language="Hindi"),
    ]

    metadata = [
        SimpleNamespace(id=99, title="Barfi!", release_year=2012, language="hi"),
    ]

    results = merge_movie_candidates(semantic, metadata, limit=10)

    assert len(results) == 1
    assert results[0].id == 1


def test_merge_movie_candidates_respects_requested_limit():
    semantic = [
        SimpleNamespace(id=1, title="Movie One", release_year=2020, language="en"),
        SimpleNamespace(id=2, title="Movie Two", release_year=2021, language="en"),
    ]

    metadata = [
        SimpleNamespace(id=3, title="Movie Three", release_year=2022, language="en"),
        SimpleNamespace(id=4, title="Movie Four", release_year=2023, language="en"),
    ]

    results = merge_movie_candidates(semantic, metadata, limit=2)

    assert len(results) == 2
    assert [movie.id for movie in results] == [1, 3]


def test_orchestration_passes_desired_tags_to_hybrid_query(monkeypatch):
    movie = make_movie(1, "Barfi!")

    engine = install_retrieval_mocks(
        monkeypatch,
        semantic_movies=[movie],
        embedding=[0.1] * 384,
    )

    parsed_query = {
        "emotion_mapping": {
            "current_emotion": {
                "movie_tags": ["sad", "melancholic"],
            },
            "desired_emotions": [
                {"movie_tags": ["uplifting", "wholesome"]},
            ],
            "desired_experiences": [
                {"movie_tags": ["feel_good", "comforting"]},
            ],
            "recommendation_tags": [
                "uplifting",
                "wholesome",
                "feel_good",
                "comforting",
            ],
        },
    }

    retrieval.retrieve_movies_for_query(
        "I want to feel happy",
        parsed_query=parsed_query,
        limit=5,
    )

    assert "I want to feel happy" in engine.received_query
    assert "uplifting" in engine.received_query
    assert "wholesome" in engine.received_query
    assert "feel_good" in engine.received_query
    assert "comforting" in engine.received_query
    assert "melancholic" not in engine.received_query
    assert "sad" not in engine.received_query


def test_metadata_retrieval_continues_after_filtered_batch(monkeypatch):
    movies = [
        {
            "id": i,
            "title": f"Movie {i}",
            "release_year": 2020,
            "language": "en",
            "genres": ["drama"],
        }
        for i in range(1, 151)
    ]

    # Only a movie in the second database batch matches.
    movies[119]["genres"] = ["comedy"]

    fake_db = FakeDB(movies)
    install_fake_db(monkeypatch, fake_db)

    monkeypatch.setattr(
        "app.services.movie_query_service.apply_list_filters",
        lambda batch, filters: [
            movie for movie in batch
            if "comedy" in movie["genres"]
        ],
    )

    results = retrieval.retrieve_movies_by_metadata(
        parsed_query={"genres": ["comedy"]},
        limit=1,
    )

    assert len(results) == 1
    assert results[0]["id"] == 120

    offsets = [
        value
        for name, value in fake_db.query_object.calls
        if name == "offset"
    ]

    assert offsets == [0, 100]
    assert fake_db.closed is True



def test_exclude_shown_movies_by_id():
    movies = [
        {"id": 1, "title": "Movie A"},
        {"id": 2, "title": "Movie B"},
    ]

    result = exclude_shown_movies(
        movies,
        exclude_movie_ids=[1],
    )

    assert [m["title"] for m in result] == ["Movie B"]


def test_exclude_shown_movies_by_normalized_title():
    movies = [
        {"id": 1, "title": "KAL HO NAA HO!"},
        {"id": 2, "title": "Movie B"},
    ]

    result = exclude_shown_movies(
        movies,
        exclude_movie_titles=["Kal Ho Naa Ho"],
    )

    assert [m["title"] for m in result] == ["Movie B"]


def test_exclude_shown_movies_with_different_ids_same_title():
    movies = [
        {"id": 101, "title": "Sanam Teri Kasam"},
        {"id": 202, "title": "Another Movie"},
    ]

    result = exclude_shown_movies(
        movies,
        exclude_movie_ids=[999],
        exclude_movie_titles=["Sanam Teri Kasam"],
    )

    assert [m["title"] for m in result] == ["Another Movie"]


def test_metadata_retrieval_does_not_hard_filter_emotional_metadata(
    monkeypatch,
):
    movie = {
        "id": 1,
        "title": "Comforting Movie",
        "genres": ["drama"],
        "primary_emotions": [],
        "secondary_emotions": [],
        "emotional_experiences": [],
        "mood_tags": [],
    }

    fake_db = FakeDB([movie])
    install_fake_db(monkeypatch, fake_db)

    captured_filters = {}

    def capture_filters(candidates, filters):
        captured_filters.update(filters)
        return candidates

    monkeypatch.setattr(
        "app.services.movie_query_service.apply_list_filters",
        capture_filters,
    )

    results = retrieval.retrieve_movies_by_metadata(
        parsed_query={
            "genres": ["drama"],
            "keywords": ["comfort"],
            "primary_emotions": ["peace"],
            "secondary_emotions": ["happiness"],
            "emotional_experiences": ["comforting"],
            "mood_tags": ["uplifting"],
            "themes": ["friendship"],
            "streaming_providers": ["Netflix"],
        },
        limit=5,
    )

    assert results == [movie]

    assert captured_filters == {
        "genres": ["drama"],
        "keywords": ["comfort"],
        "themes": ["friendship"],
        "streaming_providers": ["Netflix"],
    }

    assert fake_db.closed is True


def make_safety_review(status, reviewed_at, reviewer):
    review = {
        "status": status,
        "evidence": (
            "Violence described in the reviewed source."
            if status == "present" else None
        ),
        "source": "full_movie_review",
        "review_method": "human_review",
        "reviewer": reviewer,
        "reviewed_at": reviewed_at,
    }
    return review


def test_safety_merge_preserves_single_valid_review():
    review = make_safety_review(
        "reviewed_absent", "2026-12-28T10:00:00Z", "reviewer_1"
    )

    result = merge_content_safety_metadata(
        {"violence": review}, None
    )

    assert result["violence"] == review


def test_safety_merge_keeps_latest_same_status_review():
    older = make_safety_review(
        "reviewed_absent", "2026-12-27T10:00:00Z", "reviewer_1"
    )
    newer = make_safety_review(
        "reviewed_absent", "2026-12-28T10:00:00Z", "reviewer_2"
    )

    result = merge_content_safety_metadata(
        {"violence": older}, {"violence": newer}
    )

    assert result["violence"]["reviewer"] == "reviewer_2"
    assert older in result["violence"]["history"]


def test_safety_merge_marks_conflicting_reviews_unknown():
    present = make_safety_review(
        "present", "2026-12-27T10:00:00Z", "reviewer_1"
    )
    absent = make_safety_review(
        "reviewed_absent", "2026-12-28T10:00:00Z", "reviewer_2"
    )

    result = merge_content_safety_metadata(
        {"violence": present}, {"violence": absent}
    )

    assert result["violence"]["status"] == "unknown"
    assert present in result["violence"]["history"]
    assert absent in result["violence"]["history"]


def test_safety_merge_valid_review_overrides_unknown_status():
    valid = make_safety_review(
        "reviewed_absent", "2026-12-28T10:00:00Z", "reviewer_1"
    )

    result = merge_content_safety_metadata(
        {"violence": {"status": "unknown"}},
        {"violence": valid},
    )

    assert result["violence"]["status"] == "reviewed_absent"
    assert result["violence"]["reviewer"] == "reviewer_1"


def test_safety_merge_does_not_trust_invalid_review():
    invalid = {
        "status": "reviewed_absent",
        "source": "full_movie_review",
        "review_method": "human_review",
        "reviewed_at": "2026-12-28T10:00:00Z",
    }

    result = merge_content_safety_metadata(
        {"violence": invalid}, None
    )

    assert result["violence"] == {"status": "unknown"}


def test_safety_merge_does_not_mutate_original_metadata():
    import copy

    first = {
        "violence": make_safety_review(
            "reviewed_absent", "2026-12-27T10:00:00Z", "reviewer_1"
        )
    }
    second = {
        "violence": make_safety_review(
            "reviewed_absent", "2026-12-28T10:00:00Z", "reviewer_2"
        )
    }
    original_first = copy.deepcopy(first)
    original_second = copy.deepcopy(second)

    merge_content_safety_metadata(first, second)

    assert first == original_first
    assert second == original_second


def test_movie_metadata_merge_exposes_safety_metadata():
    first = SimpleNamespace(
        id=1,
        title="Test Movie",
        release_year=2020,
        language="en",
        content_safety_metadata={
            "violence": make_safety_review(
                "reviewed_absent",
                "2026-12-28T10:00:00Z",
                "reviewer_1",
            )
        },
    )
    second = SimpleNamespace(
        id=2,
        title="Test Movie",
        release_year=2020,
        language="en",
        content_safety_metadata=None,
    )

    result = merge_movie_metadata(first, second)

    assert (
        result.content_safety_metadata["violence"]["status"]
        == "reviewed_absent"
    )


def test_safety_merge_ignores_invalid_category_keys():
    result = merge_content_safety_metadata(
        {
            "violence": {"status": "unknown"},
            123: {"status": "unknown"},
            "unsupported_category": {"status": "unknown"},
        },
        None,
    )

    assert result == {
        "violence": {"status": "unknown"},
    }
