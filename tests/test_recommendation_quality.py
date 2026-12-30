import pytest

from app.chatbot.recommendation_quality import (
    evaluate_recommendation_quality,
)


def test_reports_fewer_results_than_requested():
    result = evaluate_recommendation_quality(
        [{"title": "Movie A"}],
        requested_count=3,
    )
    assert result["result_count"] == 1
    assert result["is_complete"] is False
    assert "fewer_results_than_requested" in result["warnings"]


def test_reports_weak_genre_relevance():
    result = evaluate_recommendation_quality(
        [
            {"title": "Movie A", "component_scores": {"genre": 0.2}},
            {"title": "Movie B", "component_scores": {"genre": 0.3}},
        ],
        parsed_query={"genres": ["Comedy"]},
    )
    assert result["weak_components"] == ["genre"]
    assert "weak_preference_relevance" in result["warnings"]


def test_does_not_flag_unrequested_components():
    result = evaluate_recommendation_quality(
        [{"title": "Movie A", "component_scores": {"genre": 0.1}}],
        parsed_query={},
    )
    assert result["weak_components"] == []
    assert result["warnings"] == []


def test_reports_duplicate_titles():
    result = evaluate_recommendation_quality(
        [{"title": "Dangal"}, {"title": "dangal"}]
    )
    assert result["duplicate_titles"] == ["dangal"]
    assert "duplicate_titles" in result["warnings"]


def test_averages_available_component_scores():
    result = evaluate_recommendation_quality(
        [
            {"title": "A", "component_scores": {"emotion": 0.6}},
            {"title": "B", "component_scores": {"emotion": 0.8}},
        ]
    )
    assert result["average_component_scores"]["emotion"] == 0.7


@pytest.mark.parametrize("recommendations", [None, "invalid", {}, []])
def test_invalid_recommendation_input_is_safe(recommendations):
    result = evaluate_recommendation_quality(recommendations)
    assert result["result_count"] == 0
    assert result["warnings"] == []


def test_accepts_actual_prepared_recommendation_structure():
    result = evaluate_recommendation_quality(
        [
            {
                "title": "Movie A",
                "recommendation_score": 0.85,
                "score_breakdown": {
                    "genre": 0.9,
                    "story": 0.8,
                },
            }
        ],
        requested_count=1,
        parsed_query={
            "genres": ["Drama"],
            "story_preferences": ["inspiring"],
        },
    )

    assert result["result_count"] == 1
    assert result["average_component_scores"]["genre"] == 0.9
    assert result["average_component_scores"]["story"] == 0.8
    assert result["warnings"] == []


class FakeCrossEncoder:
    def predict(self, pairs):
        scores = []
        for query, movie in pairs:
            scores.append(2.0 if "Jab We Met" in movie else -1.0)
        return scores


def test_cross_encoder_reranks_recommendations():
    from app.chatbot.recommendation_quality import (
        rerank_recommendations_with_cross_encoder,
    )

    recommendations = [
        {"title": "The Conjuring", "overview": "A horror film."},
        {"title": "Jab We Met", "overview": "A romantic comedy."},
    ]

    result = rerank_recommendations_with_cross_encoder(
        recommendations,
        "Hindi romantic comedy with a happy ending",
        model=FakeCrossEncoder(),
    )

    assert result[0]["title"] == "Jab We Met"
    assert result[1]["title"] == "The Conjuring"
    assert "cross_encoder_score" in result[0]


def test_cross_encoder_preserves_original_results():
    from app.chatbot.recommendation_quality import (
        rerank_recommendations_with_cross_encoder,
    )

    recommendations = [{"title": "Jab We Met"}]

    result = rerank_recommendations_with_cross_encoder(
        recommendations,
        "",
        model=FakeCrossEncoder(),
    )

    assert result == recommendations


def test_cross_encoder_handles_empty_recommendations():
    from app.chatbot.recommendation_quality import (
        rerank_recommendations_with_cross_encoder,
    )

    result = rerank_recommendations_with_cross_encoder(
        [],
        "Hindi romantic comedy",
        model=FakeCrossEncoder(),
    )

    assert result == []


def test_cross_encoder_handles_scoring_failure():
    from app.chatbot.recommendation_quality import (
        rerank_recommendations_with_cross_encoder,
    )

    class BrokenModel:
        def predict(self, pairs):
            raise RuntimeError("Model unavailable")

    recommendations = [
        {"title": "Movie A"},
        {"title": "Movie B"},
    ]

    result = rerank_recommendations_with_cross_encoder(
        recommendations,
        "Comedy",
        model=BrokenModel(),
    )

    assert [m["title"] for m in result] == [
        "Movie A",
        "Movie B",
    ]


def test_ignores_boolean_and_non_finite_component_scores():
    result = evaluate_recommendation_quality(
        [
            {"title": "A", "component_scores": {"genre": True}},
            {"title": "B", "component_scores": {"genre": float("nan")}},
            {"title": "C", "component_scores": {"genre": float("inf")}},
            {"title": "D", "component_scores": {"genre": 0.8}},
        ],
        parsed_query={"genres": ["Comedy"]},
    )
    assert result["average_component_scores"]["genre"] == 0.8


def test_untitled_movies_are_not_reported_as_duplicates():
    result = evaluate_recommendation_quality(
        [{"overview": "First movie"}, {"overview": "Second movie"}]
    )
    assert result["duplicate_titles"] == []


def test_metadata_coverage_uses_valid_movie_entries():
    result = evaluate_recommendation_quality(
        [
            {
                "title": "Movie A",
                "emotional_experiences": ["heartwarming"],
                "ending_type": "happy",
                "themes": ["friendship"],
            },
            "invalid entry",
        ],
    )
    assert result["metadata_coverage"]["emotional"] == 1.0
    assert result["metadata_coverage"]["ending"] == 1.0
    assert result["metadata_coverage"]["story"] == 1.0
