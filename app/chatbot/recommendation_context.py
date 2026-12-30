"""Safe preference reuse for contextual movie recommendations."""

from copy import deepcopy

from app.chatbot.intent_resolution import is_contextual_recommendation_request


PREFERENCE_FIELDS = (
    "genres", "language", "story_preferences", "ending_preference",
    "duration_preference", "intensity", "release_year", "min_year",
    "max_year", "min_rating", "max_rating", "min_runtime", "max_runtime",
    "content_rating", "themes", "keywords", "streaming_providers",
    "is_happy_ending", "avoid", "content_safety",
)

EMOTION_FIELDS = (
    "current_emotion", "current_emotions", "desired_emotions",
    "desired_experiences", "target_emotion", "emotion_direction",
)


def _has_value(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def resolve_contextual_recommendation_preferences(
    user_message,
    parsed_query=None,
    conversation_context=None,
):
    """Fill missing preferences from history only for contextual requests."""
    result = deepcopy(parsed_query) if isinstance(parsed_query, dict) else {}

    if not is_contextual_recommendation_request(user_message):
        return result

    if not isinstance(conversation_context, dict):
        return result

    stored = conversation_context.get("preferences")
    if not isinstance(stored, dict):
        stored = {}

    for field in PREFERENCE_FIELDS:
        if not _has_value(result.get(field)) and _has_value(stored.get(field)):
            value = deepcopy(stored[field])

            if field == "language" and isinstance(value, (list, tuple)):
                value = value[0] if len(value) == 1 else value

            result[field] = value

    for field in EMOTION_FIELDS:
        value = stored.get(field)

        # Support both nested and legacy top-level context fields.
        if not _has_value(value):
            value = conversation_context.get(field)

        if not _has_value(result.get(field)) and _has_value(value):
            result[field] = deepcopy(value)

    return result
