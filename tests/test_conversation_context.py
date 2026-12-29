from app.chatbot.conversation_context import (
    create_conversation_context,
    update_conversation_context,
    _is_follow_up_message,
    _is_new_independent_request,
)


def _previous_recommendation_context():
    context = create_conversation_context()

    context["conversation_history"] = [
        {
            "role": "user",
            "message": "Recommend a comforting Hindi movie",
        }
    ]

    context["last_user_message"] = (
        "Recommend a comforting Hindi movie"
    )

    context["preferences"]["genres"] = ["Drama"]
    context["preferences"]["language"] = "Hindi"

    context["desired_emotions"] = ["happiness"]
    context["desired_experiences"] = ["comforting"]

    return context


def test_new_hinglish_recommendation_is_not_a_follow_up():
    assert _is_follow_up_message("Kuch funny dikhao") is False


def test_hinglish_more_request_is_a_follow_up():
    assert _is_follow_up_message("Aur dikhao") is True


def test_new_hinglish_recommendation_starts_independent_request():
    context = _previous_recommendation_context()

    assert _is_new_independent_request(
        "Kuch funny dikhao",
        context,
    ) is True


def test_general_question_does_not_clear_previous_movie_preferences():
    context = _previous_recommendation_context()

    updated = update_conversation_context(
        context=context,
        parsed_query={
            "intent": "general_conversation",
            "request_type": "general",
            "raw_extraction": {
                "intent": "general_conversation",
            },
        },
        user_message="What is Python?",
    )

    assert updated["preferences"]["genres"] == ["Drama"]
    assert updated["preferences"]["language"] == "Hindi"
    assert updated["desired_emotions"] == ["happiness"]
    assert updated["desired_experiences"] == ["comforting"]
    assert updated["last_user_message"] == "What is Python?"


def test_content_safety_follow_up_merges_exclusions():
    context = _previous_recommendation_context()
    context["preferences"]["content_safety"] = {
        "strict": True,
        "exclude": ["violence"],
    }

    updated = update_conversation_context(
        context=context,
        parsed_query={
            "raw_extraction": {
                "content_safety": {
                    "strict": True,
                    "exclude": ["sexual_violence"],
                }
            }
        },
        user_message="Aur dikhao",
    )

    assert updated["preferences"]["content_safety"] == {
        "strict": True,
        "exclude": ["violence", "sexual_violence"],
    }


def test_content_safety_correction_replaces_exclusions():
    context = _previous_recommendation_context()
    context["preferences"]["content_safety"] = {
        "strict": True,
        "exclude": ["violence", "abuse"],
    }

    updated = update_conversation_context(
        context=context,
        parsed_query={
            "raw_extraction": {
                "content_safety": {
                    "strict": True,
                    "exclude": ["sexual_violence"],
                }
            }
        },
        user_message="Actually, avoid sexual violence instead",
    )

    assert updated["preferences"]["content_safety"] == {
        "strict": True,
        "exclude": ["sexual_violence"],
    }


def test_new_hinglish_request_clears_old_content_safety():
    context = _previous_recommendation_context()
    context["preferences"]["content_safety"] = {
        "strict": True,
        "exclude": ["violence"],
    }

    updated = update_conversation_context(
        context=context,
        parsed_query={
            "raw_extraction": {
                "content_safety": {
                    "strict": False,
                    "exclude": [],
                }
            }
        },
        user_message="Kuch funny dikhao",
    )

    assert updated["preferences"]["content_safety"] == {
        "strict": False,
        "exclude": [],
    }


def test_content_safety_follow_up_without_new_exclusions_preserves_old():
    context = _previous_recommendation_context()
    context["preferences"]["content_safety"] = {
        "strict": True,
        "exclude": ["violence"],
    }

    updated = update_conversation_context(
        context=context,
        parsed_query={
            "raw_extraction": {
                "content_safety": {
                    "strict": False,
                    "exclude": [],
                }
            }
        },
        user_message="Aur dikhao",
    )

    assert updated["preferences"]["content_safety"] == {
        "strict": True,
        "exclude": ["violence"],
    }
