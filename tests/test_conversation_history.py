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


def test_ordered_recommendation_movies_are_stored():
    context = create_conversation_context()

    movies = [
        {"id": 11, "title": "Movie A", "release_year": 2020},
        {"id": 22, "title": "Movie B", "release_year": 2022},
        {"id": 33, "title": "Movie C", "release_year": 2024},
    ]

    context = update_recommendation_history(
        context,
        movie_ids=[11, 22, 33],
        movie_titles=["Movie A", "Movie B", "Movie C"],
        movies=movies,
    )

    assert context["last_recommendation_movies"] == movies
    assert context["selected_movie"] is None


def test_select_second_recommended_movie():
    from app.chatbot.conversation_context import select_recommended_movie

    context = create_conversation_context()

    context = update_recommendation_history(
        context,
        movie_ids=[11, 22, 33],
        movie_titles=["Movie A", "Movie B", "Movie C"],
        movies=[
            {"id": 11, "title": "Movie A", "release_year": 2020},
            {"id": 22, "title": "Movie B", "release_year": 2022},
            {"id": 33, "title": "Movie C", "release_year": 2024},
        ],
    )

    context = select_recommended_movie(context, position=2)

    assert context["selected_movie"] == {
        "id": 22,
        "title": "Movie B",
        "release_year": 2022,
    }


def test_select_recommended_movie_by_id():
    from app.chatbot.conversation_context import select_recommended_movie

    context = create_conversation_context()

    context = update_recommendation_history(
        context,
        movies=[
            {"id": 11, "title": "Movie A", "release_year": 2020},
            {"id": 22, "title": "Movie B", "release_year": 2022},
        ],
    )

    context = select_recommended_movie(context, movie_id=22)

    assert context["selected_movie"]["title"] == "Movie B"


def test_invalid_recommendation_selection_does_not_change_selection():
    from app.chatbot.conversation_context import select_recommended_movie

    context = create_conversation_context()

    context = update_recommendation_history(
        context,
        movies=[
            {"id": 11, "title": "Movie A", "release_year": 2020},
        ],
    )

    context = select_recommended_movie(context, position=5)

    assert context["selected_movie"] is None


def test_old_context_gets_new_movie_memory_fields():
    from app.chatbot.conversation_context import _initialize_context_fields

    old_context = {
        "preferences": {},
        "conversation_history": [],
    }

    context = _initialize_context_fields(old_context)

    assert context["last_recommendation_movies"] == []
    assert context["selected_movie"] is None


def test_add_user_message_preserves_existing_preferences():
    from app.chatbot.conversation_context import add_user_message

    context = create_conversation_context()
    context["preferences"]["language"] = "Hindi"
    context["current_emotion"] = "sad"

    context = add_user_message(
        context,
        "Who directed this movie?",
    )

    assert context["conversation_history"][-1]["role"] == "user"
    assert context["conversation_history"][-1]["message"] == (
        "Who directed this movie?"
    )
    assert context["last_user_message"] == "Who directed this movie?"
    assert context["preferences"]["language"] == "Hindi"
    assert context["current_emotion"] == "sad"
