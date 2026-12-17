from app.chatbot.conversation_context import (
    create_conversation_context,
    update_recommendation_history,
    get_conversation_summary,
)


def test_recommendation_history_accumulates_ids_and_titles():
    context = create_conversation_context()

    context = update_recommendation_history(
        context,
        movie_ids=[1, 2],
        movie_titles=["Movie A", "Movie B"],
    )

    context = update_recommendation_history(
        context,
        movie_ids=[3, 4],
        movie_titles=["Movie C", "Movie D"],
    )

    assert context["shown_movie_ids"] == [1, 2, 3, 4]
    assert context["shown_movie_titles"] == [
        "Movie A", "Movie B", "Movie C", "Movie D"
    ]


def test_recommendation_history_does_not_add_duplicates():
    context = create_conversation_context()

    context = update_recommendation_history(
        context,
        movie_ids=[1, 2],
        movie_titles=["Movie A", "Movie B"],
    )

    context = update_recommendation_history(
        context,
        movie_ids=[2, 3],
        movie_titles=["Movie B", "Movie C"],
    )

    assert context["shown_movie_ids"] == [1, 2, 3]
    assert context["shown_movie_titles"] == [
        "Movie A", "Movie B", "Movie C"
    ]


def test_last_recommendation_fields_keep_latest_batch():
    context = create_conversation_context()

    context = update_recommendation_history(
        context,
        movie_ids=[1, 2],
        movie_titles=["Movie A", "Movie B"],
    )

    context = update_recommendation_history(
        context,
        movie_ids=[3],
        movie_titles=["Movie C"],
    )

    assert context["last_recommendation_ids"] == [3]
    assert context["last_recommendation_titles"] == ["Movie C"]


def test_fresh_conversation_has_empty_recommendation_history():
    context = create_conversation_context()
    summary = get_conversation_summary(context)

    assert summary["shown_movie_ids"] == []
    assert summary["shown_movie_titles"] == []
