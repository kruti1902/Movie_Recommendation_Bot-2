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
