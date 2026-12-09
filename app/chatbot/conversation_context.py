
"""
FeelFlix - Conversation Context Manager

Stores the user's conversation preferences across multiple messages.
Keeps current emotions separate from desired movie emotions and experiences.
Supports multiple simultaneous current and desired emotions.
"""

from copy import deepcopy
from datetime import datetime
import re


PREFERENCE_FIELDS = [
    "current_emotion",
    "current_emotions",
    "desired_emotions",
    "desired_experiences",
    "target_emotion",
    "emotion_direction",
    "intensity",
    "genres",
    "language",
    "story_preferences",
    "ending_preference",
    "duration_preference",
    "release_year",
    "min_year",
    "max_year",
    "min_rating",
    "max_rating",
    "min_runtime",
    "max_runtime",
    "content_rating",
    "themes",
    "keywords",
    "streaming_providers",
    "is_happy_ending",
    "avoid",
    "movie_title_query",
]


def create_conversation_context():
    """Create a fresh conversation context."""

    now = datetime.now().isoformat()

    return {
        "current_mood": None,
        "current_emotion": None,
        "current_emotions": [],
        "desired_emotions": [],
        "desired_experiences": [],
        # Legacy field retained for compatibility.
        "desired_experience": [],
        "target_mood": None,
        "emotion_direction": None,
        "preferences": {
            "genres": [],
            "language": None,
            "story_preferences": [],
            "ending_preference": None,
            "duration_preference": None,
            "release_year": None,
            "min_year": None,
            "max_year": None,
            "min_rating": None,
            "max_rating": None,
            "min_runtime": None,
            "max_runtime": None,
            "content_rating": None,
            "themes": [],
            "keywords": [],
            "streaming_providers": [],
            "is_happy_ending": None,
            "avoid": [],
            "intensity": None,
            "movie_title_query": None,
        },
        "pending_clarification": None,
        "last_assistant_question": None,
        "conversation_history": [],
        "created_at": now,
        "updated_at": now,
    }


def _get_extraction(parsed_query):
    """Get extraction data from wrapped or direct query dictionaries."""

    if not isinstance(parsed_query, dict):
        return {}

    for key in ("raw_extraction", "extraction", "extracted_data"):
        value = parsed_query.get(key)

        if isinstance(value, dict):
            return value

    return parsed_query


def _get_value(extraction, parsed_query, *keys):
    """Read a value from extraction first, then parsed query."""

    for source in (extraction, parsed_query):
        if not isinstance(source, dict):
            continue

        for key in keys:
            value = source.get(key)

            if _has_value(value):
                return value

    return None


def _has_value(value):
    """Check whether a value contains useful information."""

    if value is None:
        return False

    if isinstance(value, str) and not value.strip():
        return False

    if isinstance(value, (list, tuple, set, dict)) and not value:
        return False

    return True


def _to_list(value):
    """Normalize strings and collections into lists."""

    if not _has_value(value):
        return []

    if isinstance(value, str):
        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]

    if isinstance(value, (list, tuple, set)):
        return [
            item for item in value
            if _has_value(item)
        ]

    return [value]


def _merge_list(old_value, new_value):
    """Merge list values without duplicates."""

    old_items = _to_list(old_value)
    new_items = _to_list(new_value)

    result = list(old_items)

    for item in new_items:
        if item not in result:
            result.append(item)

    return result


def _is_preference_correction(user_message):
    """Detect wording that indicates the user is changing a preference."""

    if not isinstance(user_message, str):
        return False

    message = user_message.lower()

    correction_phrases = (
        "actually",
        "instead",
        "rather",
        "change that",
        "change it",
        "not that",
        "something else",
        "forget that",
        "make it",
    )

    return any(
        phrase in message
        for phrase in correction_phrases
    )


def _detect_current_moods(user_message):
    """
    Detect multiple explicitly stated current emotions.

    Does not treat a request for a sad movie as the user's own mood.
    """

    if not isinstance(user_message, str):
        return []

    message = user_message.lower()

    patterns = {
        "sadness": [
            r"\bi feel sad\b",
            r"\bi am sad\b",
            r"\bi'm sad\b",
            r"\bi feel really sad\b",
            r"\bi'm feeling sad\b",
            r"\bi feel depressed\b",
            r"\bi'm feeling low\b",
            r"\bi feel low\b",
            r"\bi'm too sad\b",
            r"\bi feel heartbroken\b",
            r"\bi'm heartbroken\b",
            r"\b(?:and|but|also)\s+sad\b",
            r"\b(?:and|but|also)\s+heartbroken\b",
        ],
        "happiness": [
            r"\bi feel happy\b",
            r"\bi am happy\b",
            r"\bi'm happy\b",
            r"\bi feel joyful\b",
            r"\bi'm feeling great\b",
            r"\b(?:and|but|also)\s+happy\b",
            r"\b(?:and|but|also)\s+joyful\b",
        ],
        "anger": [
            r"\bi feel angry\b",
            r"\bi am angry\b",
            r"\bi'm angry\b",
            r"\bi feel irritated\b",
            r"\bi'm frustrated\b",
            r"\b(?:and|but|also)\s+angry\b",
            r"\b(?:and|but|also)\s+frustrated\b",
            r"\b(?:and|but|also)\s+irritated\b",
        ],
        "stress": [
            r"\bi feel stressed\b",
            r"\bi am stressed\b",
            r"\bi'm stressed\b",
            r"\bi feel overwhelmed\b",
            r"\bi'm overwhelmed\b",
            r"\b(?:and|but|also)\s+stressed\b",
            r"\b(?:and|but|also)\s+overwhelmed\b",
        ],
        "anxiety": [
            r"\bi feel anxious\b",
            r"\bi am anxious\b",
            r"\bi'm anxious\b",
            r"\bi'm feeling anxious\b",
            r"\bi am feeling anxious\b",
            r"\bi feel nervous\b",
            r"\bi'm nervous\b",
            r"\bi feel worried\b",
            r"\b(?:and|but|also)\s+anxious\b",
            r"\b(?:and|but|also)\s+nervous\b",
            r"\b(?:and|but|also)\s+worried\b",
        ],
        "loneliness": [
            r"\bi feel lonely\b",
            r"\bi am lonely\b",
            r"\bi'm lonely\b",
            r"\bi feel alone\b",
            r"\b(?:and|but|also)\s+lonely\b",
            r"\b(?:and|but|also)\s+alone\b",
        ],
        "boredom": [
            r"\bi feel bored\b",
            r"\bi am bored\b",
            r"\bi'm bored\b",
            r"\b(?:and|but|also)\s+bored\b",
        ],
        "confusion": [
            r"\bi feel confused\b",
            r"\bi am confused\b",
            r"\bi'm confused\b",
            r"\b(?:and|but|also)\s+confused\b",
        ],
        "fear": [
            r"\bi feel scared\b",
            r"\bi am scared\b",
            r"\bi'm scared\b",
            r"\bi feel afraid\b",
            r"\b(?:and|but|also)\s+scared\b",
            r"\b(?:and|but|also)\s+afraid\b",
        ],
        "curiosity": [
            r"\bi feel curious\b",
            r"\bi am curious\b",
            r"\bi'm curious\b",
            r"\b(?:and|but|also)\s+curious\b",
        ],
        "hope": [
            r"\bi feel hopeful\b",
            r"\bi am hopeful\b",
            r"\bi'm hopeful\b",
            r"\b(?:and|but|also)\s+hopeful\b",
        ],
        "guilt": [
            r"\bi feel guilty\b",
            r"\bi am guilty\b",
            r"\bi'm guilty\b",
            r"\b(?:and|but|also)\s+guilty\b",
        ],
        "jealousy": [
            r"\bi feel jealous\b",
            r"\bi am jealous\b",
            r"\bi'm jealous\b",
            r"\b(?:and|but|also)\s+jealous\b",
        ],
    }

    detected_emotions = []

    for emotion, emotion_patterns in patterns.items():
        if any(
            re.search(pattern, message)
            for pattern in emotion_patterns
        ):
            detected_emotions.append(emotion)

    return detected_emotions


def _detect_current_mood(user_message):
    """
    Backwards-compatible helper.

    Returns the first detected current emotion.
    Use _detect_current_moods() for multiple emotions.
    """

    emotions = _detect_current_moods(user_message)

    return emotions[0] if emotions else None


def _detect_language(user_message):
    """Detect a clearly requested movie language."""

    if not isinstance(user_message, str):
        return None

    message = user_message.lower()

    language_patterns = {
        "Hindi": [r"\bhindi\b", r"\bbollywood\b"],
        "English": [r"\benglish\b", r"\bhollywood\b"],
        "Tamil": [r"\btamil\b"],
        "Telugu": [r"\btelugu\b"],
        "Malayalam": [r"\bmalayalam\b"],
        "Kannada": [r"\bkannada\b"],
        "Korean": [r"\bkorean\b"],
        "Japanese": [r"\bjapanese\b"],
        "Spanish": [r"\bspanish\b"],
        "French": [r"\bfrench\b"],
    }

    for language, patterns in language_patterns.items():
        if any(
            re.search(pattern, message)
            for pattern in patterns
        ):
            return language

    return None


def update_conversation_context(
    context,
    parsed_query,
    user_message=None,
):
    """
    Update context using a newly parsed message.

    Unmentioned preferences are retained.
    Explicit corrections replace previous preferences.
    Multiple current and desired emotions are supported.
    """

    if not isinstance(context, dict):
        context = create_conversation_context()

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    extraction = _get_extraction(parsed_query)
    preferences = context.setdefault("preferences", {})

    correction = _is_preference_correction(user_message)

    # --------------------------------------------------------
    # 1. Current emotions
    # --------------------------------------------------------

    current_emotions = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "current_emotions",
        )
    )

    current_emotion = _get_value(
        extraction,
        parsed_query,
        "current_emotion",
        "current_mood",
    )

    if not current_emotions and _has_value(current_emotion):
        current_emotions = _to_list(current_emotion)

    if not current_emotions:
        current_emotions = _detect_current_moods(user_message)

    if current_emotions:
        current_emotions = list(
            dict.fromkeys(current_emotions)
        )

        context["current_emotions"] = current_emotions

        # Preserve the original single-emotion field.
        context["current_emotion"] = current_emotions[0]
        context["current_mood"] = current_emotions[0]

    # --------------------------------------------------------
    # 2. Desired emotions
    # --------------------------------------------------------

    desired_emotions = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "desired_emotions",
        )
    )

    if desired_emotions:
        desired_emotions = list(
            dict.fromkeys(desired_emotions)
        )

        if correction:
            context["desired_emotions"] = desired_emotions
        else:
            context["desired_emotions"] = _merge_list(
                context.get("desired_emotions", []),
                desired_emotions,
            )

    # --------------------------------------------------------
    # 3. Desired movie experiences
    # --------------------------------------------------------

    desired_experiences = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "desired_experiences",
            "desired_experience",
        )
    )

    if (
        not desired_experiences
        and not context.get("desired_experiences")
        and context.get("desired_experience")
    ):
        desired_experiences = _to_list(
            context.get("desired_experience")
        )

    new_genres = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "genres",
        )
    )

    if not desired_experiences and new_genres:
        if any(
            "romance" in str(genre).lower()
            for genre in new_genres
        ):
            desired_experiences = ["romance"]

        elif any(
            "comedy" in str(genre).lower()
            for genre in new_genres
        ):
            desired_experiences = ["feel_good"]

    if desired_experiences:
        desired_experiences = list(
            dict.fromkeys(desired_experiences)
        )

        if correction:
            context["desired_experiences"] = desired_experiences
        else:
            context["desired_experiences"] = _merge_list(
                context.get("desired_experiences", []),
                desired_experiences,
            )

        # Legacy compatibility field.
        context["desired_experience"] = list(
            context["desired_experiences"]
        )

    # --------------------------------------------------------
    # 4. Target mood and emotion direction
    # --------------------------------------------------------

    target_emotion = _get_value(
        extraction,
        parsed_query,
        "target_emotion",
        "target_mood",
    )

    emotion_direction = _get_value(
        extraction,
        parsed_query,
        "emotion_direction",
    )

    if _has_value(target_emotion):
        context["target_mood"] = deepcopy(target_emotion)

    if _has_value(emotion_direction):
        context["emotion_direction"] = deepcopy(
            emotion_direction
        )

    # --------------------------------------------------------
    # 5. Movie genres
    # --------------------------------------------------------

    if new_genres:
        if correction:
            preferences["genres"] = list(
                dict.fromkeys(new_genres)
            )
        else:
            preferences["genres"] = _merge_list(
                preferences.get("genres", []),
                new_genres,
            )

    # --------------------------------------------------------
    # 6. Language
    # --------------------------------------------------------

    language = _get_value(
        extraction,
        parsed_query,
        "language",
    )

    if not _has_value(language):
        language = _detect_language(user_message)

    if _has_value(language):
        preferences["language"] = deepcopy(language)

    # --------------------------------------------------------
    # 7. Other movie preferences
    # --------------------------------------------------------

    for field in PREFERENCE_FIELDS:

        if field in (
            "current_emotion",
            "current_emotions",
            "desired_emotions",
            "desired_experiences",
            "target_emotion",
            "emotion_direction",
            "genres",
            "language",
        ):
            continue

        new_value = _get_value(
            extraction,
            parsed_query,
            field,
        )

        if not _has_value(new_value):
            continue

        if field in (
            "story_preferences",
            "avoid",
            "themes",
            "keywords",
            "streaming_providers",
        ):
            if correction:
                preferences[field] = _to_list(new_value)
            else:
                preferences[field] = _merge_list(
                    preferences.get(field, []),
                    new_value,
                )
        else:
            preferences[field] = deepcopy(new_value)

    # --------------------------------------------------------
    # 8. Track clarification state
    # --------------------------------------------------------

    needs_clarification = parsed_query.get(
        "needs_clarification"
    )

    clarification_question = parsed_query.get(
        "clarification_question"
    )

    if needs_clarification and clarification_question:
        context["pending_clarification"] = (
            clarification_question
        )

        context["last_assistant_question"] = (
            clarification_question
        )

    elif user_message and context.get("pending_clarification"):
        context["pending_clarification"] = None

    # --------------------------------------------------------
    # 9. Save conversation message
    # --------------------------------------------------------

    if user_message:
        context.setdefault(
            "conversation_history", []
        ).append({
            "role": "user",
            "message": user_message,
            "timestamp": datetime.now().isoformat(),
        })

    context["updated_at"] = datetime.now().isoformat()

    return context


def add_assistant_message(context, assistant_message):
    """Save FeelFlix's response in conversation history."""

    if not isinstance(context, dict):
        context = create_conversation_context()

    if assistant_message:
        context.setdefault(
            "conversation_history", []
        ).append({
            "role": "assistant",
            "message": assistant_message,
            "timestamp": datetime.now().isoformat(),
        })

    context["updated_at"] = datetime.now().isoformat()

    return context


def get_conversation_summary(context):
    """Return the important remembered preferences."""

    if not isinstance(context, dict):
        context = create_conversation_context()

    preferences = context.get("preferences", {})

    return {
        "current_mood": context.get("current_mood"),
        "current_emotion": context.get("current_emotion"),
        "current_emotions": context.get("current_emotions", []),
        "desired_emotions": context.get("desired_emotions", []),
        "desired_experiences": context.get(
            "desired_experiences",
            context.get("desired_experience", []),
        ),
        "desired_experience": context.get(
            "desired_experience",
            [],
        ),
        "target_mood": context.get("target_mood"),
        "emotion_direction": context.get("emotion_direction"),
        "pending_clarification": context.get(
            "pending_clarification"
        ),
        "last_assistant_question": context.get(
            "last_assistant_question"
        ),
        "preferences": deepcopy(preferences),
        "total_messages": len(
            context.get("conversation_history", [])
        ),
    }


def reset_conversation_context():
    """Start a completely new conversation."""

    return create_conversation_context()
