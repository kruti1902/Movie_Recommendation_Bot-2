
from types import SimpleNamespace

from app.services.ranking_service import (
    calculate_movie_score,
    diversify_ranked_movies,
    has_severe_negative_content,
    rank_movies,
)


def make_movie(
    title,
    experiences=None,
    primary=None,
    secondary=None,
    genres=None,
    intensity=3,
    rating=8.0,
    popularity=100,
    similarity=0.2,
    ending="happy",
):
    return SimpleNamespace(
        title=title,
        emotional_experiences=experiences or [],
        primary_emotions=primary or [],
        secondary_emotions=secondary or [],
        genres=genres or [],
        intensity=intensity,
        rating=rating,
        popularity=popularity,
        similarity_distance=similarity,
        ending_type=ending,
    )


TEST_CASES = [
    {
        "name": "Cute romance",
        "query": {
            "desired_experiences": ["cute_romance"],
            "desired_emotions": ["love"],
            "genres": ["Romance"],
        },
        "good": make_movie(
            "Cute Love Story",
            ["cute_romance", "feel_good"],
            ["love", "happiness"],
            genres=["Romance", "Comedy"],
        ),
        "bad": make_movie(
            "Dark Thriller",
            ["suspenseful"],
            ["fear"],
            genres=["Thriller"],
        ),
    },
    {
        "name": "Tearjerker",
        "query": {
            "desired_experiences": ["tearjerker"],
            "desired_emotions": ["sadness"],
        },
        "good": make_movie(
            "Emotional Drama",
            ["tearjerker"],
            ["sadness", "love"],
            genres=["Drama"],
        ),
        "bad": make_movie(
            "Action Thriller",
            ["suspenseful"],
            ["fear", "anger"],
            genres=["Action", "Thriller"],
        ),
    },
    {
        "name": "Feel-good movie",
        "query": {
            "desired_experiences": ["feel_good"],
            "desired_emotions": ["happiness"],
        },
        "good": make_movie(
            "Happy Journey",
            ["feel_good", "wholesome"],
            ["happiness", "hope"],
            genres=["Comedy", "Drama"],
        ),
        "bad": make_movie(
            "Tragic Story",
            ["tearjerker", "tragic"],
            ["sadness", "grief"],
            genres=["Drama"],
        ),
    },
    {
        "name": "Comforting movie",
        "query": {
            "desired_experiences": ["comforting"],
            "desired_emotions": ["peace"],
        },
        "good": make_movie(
            "Comforting Story",
            ["comforting", "relaxing"],
            ["peace", "hope"],
        ),
        "bad": make_movie(
            "Intense Horror",
            ["emotionally_intense"],
            ["fear"],
            genres=["Horror"],
        ),
    },
    {
        "name": "Intense thriller",
        "query": {
            "desired_experiences": ["suspenseful"],
            "genres": ["Thriller"],
            "intensity": 4,
        },
        "good": make_movie(
            "Suspense Thriller",
            ["suspenseful", "mysterious"],
            ["fear", "curiosity"],
            genres=["Thriller"],
            intensity=4,
        ),
        "bad": make_movie(
            "Light Romance",
            ["cute_romance", "feel_good"],
            ["love", "happiness"],
            genres=["Romance"],
            intensity=1,
        ),
    },
    {
        "name": "Scary horror",
        "query": {
            "desired_experiences": ["emotionally_intense"],
            "genres": ["Horror"],
            "intensity": 4,
        },
        "good": make_movie(
            "Scary Horror",
            ["emotionally_intense"],
            ["fear"],
            genres=["Horror"],
            intensity=4,
        ),
        "bad": make_movie(
            "Light Comedy",
            ["feel_good"],
            ["happiness"],
            genres=["Comedy"],
            intensity=1,
        ),
    },
    {
        "name": "Motivational movie",
        "query": {
            "desired_experiences": ["motivational"],
        },
        "good": make_movie(
            "Inspirational Journey",
            ["motivational", "empowering"],
            ["hope", "confidence"],
        ),
        "bad": make_movie(
            "Romantic Comedy",
            ["cute_romance"],
            ["love", "happiness"],
            genres=["Romance", "Comedy"],
        ),
    },
    {
        "name": "Mysterious movie",
        "query": {
            "desired_experiences": ["mysterious"],
        },
        "good": make_movie(
            "Hidden Truth",
            ["mysterious", "suspenseful"],
            ["curiosity", "fear"],
            genres=["Thriller"],
        ),
        "bad": make_movie(
            "Feel Good Comedy",
            ["feel_good"],
            ["happiness"],
            genres=["Comedy"],
        ),
    },
    {
        "name": "Wholesome movie",
        "query": {
            "desired_experiences": ["wholesome"],
        },
        "good": make_movie(
            "Family Journey",
            ["wholesome", "comforting"],
            ["love", "happiness"],
            genres=["Drama", "Family"],
        ),
        "bad": make_movie(
            "Dark Revenge",
            ["revenge_driven"],
            ["anger"],
            genres=["Action"],
        ),
    },
    {
        "name": "Desired emotion over current emotion",
        "query": {
            "current_emotions": ["sadness"],
            "desired_emotions": ["happiness"],
            "desired_experiences": ["feel_good"],
        },
        "good": make_movie(
            "Uplifting Story",
            ["feel_good"],
            ["happiness", "hope"],
        ),
        "bad": make_movie(
            "Sad Story",
            ["tearjerker"],
            ["sadness", "grief"],
        ),
    },
    {
        "name": "Multiple desired emotions",
        "query": {
            "desired_emotions": ["love", "happiness"],
        },
        "good": make_movie(
            "Romantic Feel Good",
            ["feel_good", "cute_romance"],
            ["love", "happiness"],
        ),
        "bad": make_movie(
            "Dark Suspense",
            ["suspenseful"],
            ["fear"],
        ),
    },
    {
        "name": "Happy ending",
        "query": {
            "ending_preference": "happy",
        },
        "good": make_movie(
            "Happy Ending Film",
            ending="happy",
        ),
        "bad": make_movie(
            "Tragic Ending Film",
            ending="sad",
        ),
    },
]


def run_tests():
    print("\n========== FEELFLIX RANKING TESTS ==========\n")

    passed = 0

    for case in TEST_CASES:
        good_score = calculate_movie_score(
            case["good"], case["query"]
        )["final_score"]

        bad_score = calculate_movie_score(
            case["bad"], case["query"]
        )["final_score"]

        success = good_score > bad_score

        if success:
            passed += 1

        print(
            f"{'PASS' if success else 'FAIL'} | "
            f"{case['name']} | "
            f"Good: {good_score} | Bad: {bad_score}"
        )

    print(f"\nResult: {passed}/{len(TEST_CASES)} passed")

    # Check ranking order.
    movies = [
        TEST_CASES[1]["bad"],
        TEST_CASES[1]["good"],
    ]

    ranked = rank_movies(
        movies,
        TEST_CASES[1]["query"],
        top_k=2,
    )

    assert ranked[0]["movie"].title == "Emotional Drama"

    print("PASS | Ranking order")
    print("\n========== TESTS COMPLETED ==========\n")


if __name__ == "__main__":
    run_tests()


# --------------------------------------------------
# PYTEST-COLLECTED RANKING TESTS
# --------------------------------------------------

import pytest


@pytest.mark.parametrize(
    "case",
    TEST_CASES,
    ids=[case["name"] for case in TEST_CASES],
)
def test_ranking_scenarios(case):
    good_score = calculate_movie_score(
        case["good"],
        case["query"],
    )["final_score"]

    bad_score = calculate_movie_score(
        case["bad"],
        case["query"],
    )["final_score"]

    assert good_score > bad_score, (
        f"{case['name']}: expected matching movie to rank higher. "
        f"Good={good_score}, Bad={bad_score}"
    )


def test_ranking_order():
    movies = [
        TEST_CASES[1]["bad"],
        TEST_CASES[1]["good"],
    ]

    ranked = rank_movies(
        movies,
        TEST_CASES[1]["query"],
        top_k=2,
    )

    assert ranked[0]["movie"].title == "Emotional Drama"


def test_lighthearted_story_ranks_above_dark_comedy():
    query = {"story_preferences": ["light-hearted"]}

    light_movie = {
        "title": "Feel Good Comedy",
        "emotional_experiences": ["feel_good", "playful"],
        "mood_tags": ["cheerful"],
        "themes": ["wholesome"],
        "keywords": ["funny", "lighthearted"],
        "emotional_tone": "cheerful",
        "overview": "A funny and uplifting journey.",
        "storyline": "A cheerful story about friendship.",
        "tagline": "A joyful adventure.",
    }

    dark_movie = {
        "title": "Disturbing Dark Comedy",
        "emotional_experiences": ["dark_comedy"],
        "mood_tags": ["dark"],
        "themes": ["disturbing"],
        "keywords": ["dark humor", "tragedy"],
        "emotional_tone": "dark",
        "overview": "A disturbing story involving tragedy.",
        "storyline": "Dark humor mixed with serious themes.",
        "tagline": "A bleak story.",
    }

    light_score = calculate_movie_score(
        light_movie, query
    )["component_scores"]["story"]

    dark_score = calculate_movie_score(
        dark_movie, query
    )["component_scores"]["story"]

    assert light_score > dark_score


def test_dark_comedy_is_rewarded_when_explicitly_requested():
    query = {"story_preferences": ["dark_comedy"]}

    dark_movie = {
        "title": "Dark Comedy",
        "emotional_experiences": ["dark_comedy"],
        "themes": ["dark_comedy"],
        "keywords": ["dark humor"],
        "emotional_tone": "dark",
    }

    ordinary_movie = {
        "title": "Ordinary Comedy",
        "emotional_experiences": ["feel_good"],
        "themes": [],
        "keywords": ["family"],
        "emotional_tone": "cheerful",
    }

    dark_score = calculate_movie_score(
        dark_movie, query
    )["component_scores"]["story"]

    ordinary_score = calculate_movie_score(
        ordinary_movie, query
    )["component_scores"]["story"]

    assert dark_score > ordinary_score


def test_comedy_without_story_metadata_gets_neutral_story_score():
    movie = make_movie("Ordinary Comedy", genres=["Comedy"])

    result = calculate_movie_score(
        movie,
        {"story_preferences": ["light-hearted"]},
    )

    assert result["component_scores"]["story"] == 0.5


def test_feel_good_movie_ranks_above_mixed_revenge_movie():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    good = make_movie(
        "Uplifting Story",
        ["feel_good", "comforting"],
        ["happiness", "peace"],
    )

    mixed = make_movie(
        "Revenge Story",
        ["feel_good", "revenge_driven"],
        ["happiness", "peace"],
    )

    good_score = calculate_movie_score(good, query)["final_score"]
    mixed_score = calculate_movie_score(mixed, query)["final_score"]

    assert good_score > mixed_score, (
        f"Mixed revenge content was not penalized: "
        f"good={good_score}, mixed={mixed_score}"
    )


def test_tagged_feel_good_movie_ranks_above_disturbing_untagged_movie():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness"],
    }

    good = make_movie(
        "Uplifting Story",
        ["feel_good", "comforting"],
        ["happiness"],
    )

    disturbing = make_movie(
        "Happiness",
        rating=8.0,
        popularity=100,
    )
    disturbing.keywords = [
        "rape", "pedophilia", "stalker", "unhappiness"
    ]
    disturbing.overview = "A disturbing and bleak story."

    good_score = calculate_movie_score(good, query)["final_score"]
    disturbing_score = calculate_movie_score(
        disturbing, query
    )["final_score"]

    assert good_score > disturbing_score, (
        f"Disturbing untagged movie ranked too highly: "
        f"good={good_score}, disturbing={disturbing_score}"
    )


def test_mood_change_excludes_unrelated_emotional_tags():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness"],
    }

    relevant_movie = make_movie(
        "Feel Good Movie",
        experiences=["feel_good"],
        primary=["happiness"],
    )

    unrelated_movie = make_movie(
        "Sad Drama",
        experiences=["heartbreaking"],
        primary=["sadness"],
    )

    ranked = rank_movies(
        [unrelated_movie, relevant_movie],
        parsed_query=query,
        top_k=10,
    )

    titles = [item["movie"].title for item in ranked]

    assert titles == ["Feel Good Movie"]


def test_mood_change_returns_empty_when_no_movies_match():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness"],
    }

    movies = [
        make_movie(
            "Sad Drama",
            experiences=["heartbreaking"],
            primary=["sadness"],
        ),
        make_movie(
            "Dark Thriller",
            experiences=["dark"],
            primary=["fear"],
        ),
    ]

    ranked = rank_movies(
        movies,
        parsed_query=query,
        top_k=10,
    )

    assert ranked == []


def test_comedy_focused_movie_scores_higher_than_mixed_genres():
    query = {"genres": ["Comedy"]}

    focused = make_movie(
        "Comedy Focus",
        genres=["Comedy"],
    )

    mixed = make_movie(
        "Comedy Romance Drama",
        genres=["Comedy", "Romance", "Drama"],
    )

    focused_score = calculate_movie_score(
        focused, query
    )["component_scores"]["genre"]

    mixed_score = calculate_movie_score(
        mixed, query
    )["component_scores"]["genre"]

    assert focused_score > mixed_score


def test_genre_score_supports_tmdb_genre_dictionary():
    movie = make_movie(
        "Comedy Film",
        genres={"id": 35, "name": "Comedy"},
    )

    result = calculate_movie_score(
        movie, {"genres": ["Comedy"]}
    )

    assert result["component_scores"]["genre"] == 1.0


def test_genre_score_supports_list_of_tmdb_genre_dictionaries():
    movie = make_movie(
        "Comedy Romance",
        genres=[
            {"id": 35, "name": "Comedy"},
            {"id": 10749, "name": "Romance"},
        ],
    )

    result = calculate_movie_score(
        movie, {"genres": ["Comedy"]}
    )

    assert result["component_scores"]["genre"] == 0.7 + 0.3 / 2


def test_missing_genres_keep_neutral_genre_score():
    movie = make_movie("Unknown Genre Film")

    result = calculate_movie_score(
        movie, {"genres": ["Comedy"]}
    )

    assert result["component_scores"]["genre"] == 0.5


def test_diversity_does_not_override_meaningful_relevance_difference():
    movies = [
        {
            "movie": SimpleNamespace(
                overview="A story about friendship and family",
            ),
            "score": 0.90,
        },
        {
            "movie": SimpleNamespace(
                overview="A story about friendship and family",
            ),
            "score": 0.80,
        },
        {
            "movie": SimpleNamespace(
                overview="A completely different space adventure",
            ),
            "score": 0.70,
        },
    ]

    ranked = diversify_ranked_movies(
        movies,
        top_k=3,
    )

    assert [item["score"] for item in ranked] == [
        0.90, 0.80, 0.70
    ]


def test_diversity_can_reorder_movies_with_close_relevance_scores():
    movies = [
        {
            "movie": SimpleNamespace(
                overview="A story about friendship and family",
            ),
            "score": 0.90,
        },
        {
            "movie": SimpleNamespace(
                overview="A story about friendship and family",
            ),
            "score": 0.84,
        },
        {
            "movie": SimpleNamespace(
                overview="A completely different space adventure",
            ),
            "score": 0.83,
        },
    ]

    ranked = diversify_ranked_movies(
        movies,
        top_k=3,
    )

    assert ranked[0]["score"] == 0.90
    assert ranked[1]["score"] == 0.83
    assert ranked[2]["score"] == 0.84



def test_comforting_request_penalizes_severe_negative_content():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    good = make_movie(
        "Comforting Story",
        ["comforting"],
        ["peace"],
    )

    disturbing = make_movie(
        "Disturbing Story",
        ["comforting"],
        ["peace"],
    )
    disturbing.keywords = ["sexual assault"]
    disturbing.overview = "A disturbing story."

    good_score = calculate_movie_score(good, query)["final_score"]
    bad_score = calculate_movie_score(disturbing, query)["final_score"]

    assert good_score > bad_score


def test_peaceful_request_penalizes_conflicting_experiences():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["peaceful"],
        "desired_emotions": ["peace"],
    }

    good = make_movie(
        "Peaceful Story",
        ["peaceful"],
        ["peace"],
    )

    conflicting = make_movie(
        "Revenge Story",
        ["peaceful", "revenge_driven"],
        ["peace"],
    )

    good_score = calculate_movie_score(good, query)["final_score"]
    bad_score = calculate_movie_score(conflicting, query)["final_score"]

    assert good_score > bad_score


def test_mood_change_does_not_accept_explicitly_conflicting_experience():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    good = make_movie(
        "Comforting Story",
        ["comforting"],
        ["peace"],
    )

    conflicting = make_movie(
        "Mixed Revenge Story",
        ["comforting", "revenge_driven"],
        ["peace"],
    )

    ranked = rank_movies(
        [conflicting, good],
        parsed_query=query,
        top_k=10,
    )

    assert [item["movie"].title for item in ranked] == [
        "Comforting Story"
    ]


def test_mood_change_keeps_untagged_movie_as_fallback():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    untagged = make_movie(
        "Unknown Story",
        experiences=[],
        primary=[],
        secondary=[],
    )

    ranked = rank_movies(
        [untagged],
        parsed_query=query,
        top_k=10,
    )

    assert [item["movie"].title for item in ranked] == [
        "Unknown Story"
    ]


def test_uplifting_alias_triggers_positive_mood_protection():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["uplifting"],
        "desired_emotions": ["happy"],
    }

    movie = make_movie(
        "Uplifting Story",
        ["feel_good"],
        ["happy"],
    )
    movie.keywords = ["sexual assault"]

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.0


def test_positive_alias_triggers_positive_mood_protection():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["positive"],
        "desired_emotions": ["happy"],
    }

    movie = make_movie(
        "Positive Story",
        ["feel_good"],
        ["happy"],
    )
    movie.keywords = ["sexual assault"]

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.0


def test_bittersweet_experience_penalty_is_preserved_for_comforting():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    normal = make_movie(
        "Comforting Story",
        ["comforting"],
        ["peace"],
    )

    bittersweet = make_movie(
        "Bittersweet Story",
        ["comforting", "bittersweet"],
        ["peace"],
    )

    normal_score = calculate_movie_score(
        normal, query
    )["component_scores"]["experience"]

    bittersweet_score = calculate_movie_score(
        bittersweet, query
    )["component_scores"]["experience"]

    assert bittersweet_score == normal_score - 0.10


def test_match_request_does_not_apply_bittersweet_mood_change_penalty():
    query = {
        "emotion_direction": "MATCH",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    normal = make_movie(
        "Comforting Story",
        ["comforting"],
        ["peace"],
    )

    bittersweet = make_movie(
        "Bittersweet Story",
        ["comforting", "bittersweet"],
        ["peace"],
    )

    normal_score = calculate_movie_score(
        normal, query
    )["component_scores"]["experience"]

    bittersweet_score = calculate_movie_score(
        bittersweet, query
    )["component_scores"]["experience"]

    assert bittersweet_score == normal_score


def test_mood_change_caps_score_without_emotional_evidence():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    movie = make_movie(
        "Unknown Story",
        experiences=[],
        primary=[],
        secondary=[],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.30


def test_mood_change_caps_score_with_experience_only():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    movie = make_movie(
        "Experience Only",
        experiences=["comforting"],
        primary=[],
        secondary=[],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.45


def test_mood_change_caps_score_with_emotion_only():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    movie = make_movie(
        "Emotion Only",
        experiences=[],
        primary=["peace"],
        secondary=[],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.45


def test_mood_change_does_not_cap_score_with_both_evidence_types():
    query = {
        "emotion_direction": "CHANGE",
        "desired_experiences": ["comforting"],
        "desired_emotions": ["peace"],
    }

    movie = make_movie(
        "Comforting Story",
        experiences=["comforting"],
        primary=["peace"],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] > 0.45


def test_severe_negative_detector_normalizes_underscores():
    movie = SimpleNamespace(
        keywords=["sexual_assault"],
        overview="",
        storyline="",
    )

    assert has_severe_negative_content(movie) is True


def test_severe_negative_detector_checks_themes():
    movie = SimpleNamespace(
        keywords=[],
        overview="A family story.",
        storyline="",
        themes=["child abuse"],
    )

    assert has_severe_negative_content(movie) is True


def test_severe_negative_detector_avoids_partial_word_matches():
    movie = SimpleNamespace(
        keywords=["unhappiness"],
        overview="A story about everyday life.",
        storyline="",
    )

    assert has_severe_negative_content(movie) is False


def test_explore_positive_request_excludes_severe_negative_content():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    good = make_movie(
        "Uplifting Story",
        ["feel_good", "comforting"],
        ["happiness", "peace"],
    )

    disturbing = make_movie(
        "Happiness",
        ["feel_good"],
        ["happiness"],
    )
    disturbing.keywords = ["pedophilia", "rape", "stalker"]

    ranked = rank_movies(
        [disturbing, good],
        parsed_query=query,
        top_k=5,
    )

    titles = [item["movie"].title for item in ranked]

    assert "Happiness" not in titles
    assert "Uplifting Story" in titles


def test_positive_explore_caps_score_without_emotional_evidence():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    movie = make_movie(
        "Unknown Feel-Good Story",
        experiences=[],
        primary=[],
        secondary=[],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.30


def test_positive_explore_caps_score_with_experience_only():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    movie = make_movie(
        "Experience Only",
        experiences=["feel_good"],
        primary=[],
        secondary=[],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] == 0.45


def test_positive_explore_does_not_cap_score_with_both_evidence_types():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    movie = make_movie(
        "Verified Feel-Good Story",
        experiences=["feel_good"],
        primary=["happiness", "peace"],
    )

    result = calculate_movie_score(movie, query)

    assert result["final_score"] > 0.45


def test_positive_explore_excludes_unrelated_emotional_metadata():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    good = make_movie(
        "Uplifting Story",
        experiences=["feel_good"],
        primary=["happiness"],
    )

    unrelated = make_movie(
        "Sad Drama",
        experiences=["heartbreaking"],
        primary=["sadness"],
    )

    ranked = rank_movies(
        [unrelated, good],
        parsed_query=query,
        top_k=5,
    )

    titles = [item["movie"].title for item in ranked]

    assert "Uplifting Story" in titles
    assert "Sad Drama" not in titles


def test_positive_explore_keeps_untagged_movies_as_fallback():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    untagged = make_movie(
        "Unknown Story",
        experiences=[],
        primary=[],
        secondary=[],
    )

    ranked = rank_movies(
        [untagged],
        parsed_query=query,
        top_k=5,
    )

    assert [item["movie"].title for item in ranked] == [
        "Unknown Story"
    ]


def test_positive_feel_good_explore_applies_stronger_bittersweet_penalty():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["feel_good"],
        "desired_emotions": ["happiness", "peace"],
    }

    normal = make_movie(
        "Feel Good Story",
        ["feel_good"],
        ["happiness", "peace"],
    )

    bittersweet = make_movie(
        "Bittersweet Feel Good Story",
        ["feel_good", "bittersweet"],
        ["happiness", "peace"],
    )

    normal_score = calculate_movie_score(
        normal, query
    )["component_scores"]["experience"]

    bittersweet_score = calculate_movie_score(
        bittersweet, query
    )["component_scores"]["experience"]

    assert bittersweet_score == normal_score - 0.20


def test_positive_non_feel_good_explore_keeps_existing_bittersweet_penalty():
    query = {
        "emotion_direction": "EXPLORE",
        "desired_experiences": ["healing"],
        "desired_emotions": ["peace"],
    }

    normal = make_movie(
        "Healing Story",
        ["healing"],
        ["peace"],
    )

    bittersweet = make_movie(
        "Bittersweet Healing Story",
        ["healing", "bittersweet"],
        ["peace"],
    )

    normal_score = calculate_movie_score(
        normal, query
    )["component_scores"]["experience"]

    bittersweet_score = calculate_movie_score(
        bittersweet, query
    )["component_scores"]["experience"]

    assert bittersweet_score == normal_score - 0.10
