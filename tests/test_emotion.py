import pytest

from app.emotion import emotion_extractor as extractor


def test_default_extraction_has_consistent_structure():
    result = extractor.get_default_extraction()

    assert result["intent"] == "general_conversation"
    assert result["current_emotions"] == []
    assert result["desired_emotions"] == []
    assert result["desired_experiences"] == []
    assert result["confidence"] == 0.0


def test_validation_normalizes_emotion_aliases():
    result = extractor.validate_extraction({
        "intent": "emotion_based_recommendation",
        "desired_emotions": ["happy"],
        "confidence": 0.9,
    })

    assert "happiness" in result["desired_emotions"]
    assert result["confidence"] == 0.9


def test_validation_rejects_invalid_intent_and_confidence():
    result = extractor.validate_extraction({
        "intent": "unknown_intent",
        "confidence": 5,
    })

    assert result["intent"] == "general_conversation"
    assert result["confidence"] == 0.0


def test_validation_rejects_unsupported_experiences():
    result = extractor.validate_extraction({
        "desired_experiences": ["not_a_real_experience"],
    })

    assert result["desired_experiences"] == []


def test_local_extraction_understands_sad_to_uplifting_request():
    result = extractor.extract_emotion_locally(
        "I feel sad but want something uplifting"
    )

    assert "sadness" in result["current_emotions"]
    assert "feel_good" in result["desired_experiences"]
    assert "happiness" in result["desired_emotions"]
    assert result["emotion_direction"] == "CHANGE"


def test_local_extraction_understands_cute_romance():
    result = extractor.extract_emotion_locally(
        "Recommend a cute romantic movie"
    )

    assert "cute_romance" in result["desired_experiences"]
    assert "love" in result["desired_emotions"]


def test_local_extraction_understands_psychological_thriller():
    result = extractor.extract_emotion_locally(
        "I want a psychological thriller"
    )

    assert "psychological_thriller" in result["desired_experiences"]


def test_gemini_failure_uses_local_fallback(monkeypatch):
    def fail_gemini(_prompt):
        raise RuntimeError("Simulated Gemini failure")

    monkeypatch.setattr(
        extractor,
        "generate_response",
        fail_gemini,
    )

    result = extractor.extract_emotion_and_intent(
        "I feel sad but want something uplifting"
    )

    assert "sadness" in result["current_emotions"]
    assert "feel_good" in result["desired_experiences"]
    assert result["emotion_direction"] == "CHANGE"


def test_empty_local_message_returns_default():
    result = extractor.extract_emotion_locally("")

    assert result["intent"] == "general_conversation"
    assert result["current_emotions"] == []
    assert result["desired_experiences"] == []


def test_simple_conversation_skips_gemini_extraction(monkeypatch):
    calls = []

    def track_gemini_call(prompt):
        calls.append(prompt)
        raise RuntimeError("Unexpected Gemini call")

    monkeypatch.setattr(
        extractor,
        "generate_response",
        track_gemini_call,
    )

    result = extractor.extract_emotion_and_intent("Hi")

    assert result["intent"] == "general_conversation"
    assert calls == []


def test_movie_recommendation_still_uses_gemini(monkeypatch):
    calls = []

    def fake_gemini(prompt):
        calls.append(prompt)
        return '{"intent": "genre_based_recommendation", "genres": ["Romance"], "confidence": 0.95}'

    monkeypatch.setattr(
        extractor,
        "generate_response",
        fake_gemini,
    )

    result = extractor.extract_emotion_and_intent(
        "Recommend a romantic movie"
    )

    assert calls
    assert result["intent"] == "genre_based_recommendation"
    assert "Romance" in result["genres"]


def test_local_extraction_understands_comforting_ending():
    result = extractor.extract_emotion_locally(
        "Recommend a movie with a comforting ending"
    )

    assert result["ending_preference"] == "happy"


@pytest.mark.parametrize(
    "message",
    [
        "no thank you",
        "no thanks",
        "No, thank you.",
        "No, thanks!",
        "not now",
    ],
)
def test_polite_refusals_skip_gemini(monkeypatch, message):
    def unexpected_gemini_call(prompt):
        raise AssertionError("Gemini should not be called")

    monkeypatch.setattr(
        extractor,
        "generate_response",
        unexpected_gemini_call,
    )

    result = extractor.extract_emotion_and_intent(message)

    assert result["intent"] == "general_conversation"


@pytest.mark.parametrize(
    "message",
    [
        "Hello!",
        "Hey there",
        "Good morning",
        "How are you?",
        "What's up?",
        "Thank you so much",
        "You're welcome",
        "Okay",
        "Got it!",
        "Sounds good",
        "Perfect!",
        "Bye",
        "Goodbye!",
        "See you later",
        "Take care",
        "Have a nice day",
        "That's all",
    ],
)
def test_common_social_messages_skip_gemini(monkeypatch, message):
    def unexpected_gemini_call(prompt):
        raise AssertionError("Gemini should not be called for social messages")

    monkeypatch.setattr(
        extractor,
        "generate_response",
        unexpected_gemini_call,
    )

    result = extractor.extract_emotion_and_intent(message)

    assert result["intent"] == "general_conversation"


def test_greeting_with_movie_request_is_not_treated_as_social_only():
    result = extractor.extract_emotion_and_intent(
        "Hi, recommend a Hindi comedy movie"
    )

    assert result["intent"] == "genre_based_recommendation"
    assert "Comedy" in result["genres"]
    assert result["language"] == "Hindi"


def test_local_extraction_understands_rough_week_as_stress():
    result = extractor.extract_emotion_locally(
        "I had a really rough week at work, "
        "give me something comforting"
    )

    assert "stress" in result["current_emotions"]
    assert "comforting" in result["desired_experiences"]
    assert result["emotion_direction"] == "CHANGE"


def test_local_extraction_understands_broad_negative_content_exclusion():
    result = extractor.extract_emotion_locally(
        "Recommend something comforting where nothing bad happens"
    )

    assert "tragic" in result["avoid"]
    assert "violence" in result["avoid"]
    assert "heartbreaking" in result["avoid"]


def test_successful_gemini_result_preserves_missing_explicit_language(monkeypatch):
    def fake_gemini(_prompt):
        return (
            '{"intent": "emotion_based_recommendation", '
            '"desired_experiences": ["comforting"], '
            '"desired_emotions": ["peace"], '
            '"confidence": 0.9}'
        )

    monkeypatch.setattr(extractor, "generate_response", fake_gemini)

    result = extractor.extract_emotion_and_intent(
        "Recommend a Hindi movie that makes me happy"
    )

    assert result["language"] == "Hindi"
    assert "comforting" in result["desired_experiences"]
    assert "peace" in result["desired_emotions"]

def test_explicit_user_language_overrides_conflicting_gemini_language(monkeypatch):
    def fake_gemini(_prompt):
        return (
            '{"intent": "emotion_based_recommendation", '
            '"language": "English", '
            '"desired_experiences": ["comforting"], '
            '"confidence": 0.9}'
        )

    monkeypatch.setattr(extractor, "generate_response", fake_gemini)

    result = extractor.extract_emotion_and_intent(
        "Recommend a Hindi movie that makes me happy"
    )

    assert result["language"] == "Hindi"
    assert "comforting" in result["desired_experiences"]


def test_negated_language_is_not_extracted():
    result = extractor.extract_emotion_locally(
        "Recommend a movie, not Hindi"
    )

    assert result["language"] is None


def test_requested_language_survives_negation_of_another_language():
    result = extractor.extract_emotion_locally(
        "Recommend a Hindi movie, not English"
    )

    assert result["language"] == "Hindi"
