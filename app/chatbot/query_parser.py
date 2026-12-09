
from typing import Any, Dict, List, Optional
import re

from app.emotion.emotion_extractor import (
    extract_emotion_and_intent,
)
from app.emotion.emotion_classifier import (
    classify_emotion_request,
)
from app.emotion.mood_strategy import (
    build_mood_strategy,
)
from app.emotion.emotion_mapper import (
    map_user_preferences,
)


# ============================================================
# 1. DEFAULT QUERY STRUCTURE
# ============================================================

def get_default_query() -> Dict[str, Any]:
    """Return the default structured movie query."""

    return {
        "intent": "general_conversation",
        "request_type": "general",
        "current_emotion": None,
        "desired_emotions": [],
        "desired_experiences": [],
        "target_emotion": None,
        "emotion_direction": None,
        "recommendation_strategy": "general_recommendation",
        "genres": [],
        "language": None,
        "story_preferences": [],
        "ending_preference": "any",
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
        "movie_title_query": None,
        "needs_clarification": False,
        "clarification_question": None,
        "emotion_mapping": {},
        "mood_strategy": {},
        "raw_extraction": {},
        "latest_extraction": {},
        "classification": {},
    }


# ============================================================
# 2. CLEAN VALUES
# ============================================================

def clean_list(value: Any) -> List[str]:
    """Convert a value into a clean list of strings."""

    if isinstance(value, str):
        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]

    if isinstance(value, (list, tuple, set)):
        return [
            item.strip()
            for item in value
            if isinstance(item, str) and item.strip()
        ]

    return []


def has_value(value: Any) -> bool:
    """Check whether a value contains useful information."""

    if value is None:
        return False

    if isinstance(value, str) and not value.strip():
        return False

    if isinstance(value, (list, tuple, set, dict)) and not value:
        return False

    return True


def detect_language(user_message: str) -> Optional[str]:
    """Detect an explicitly requested movie language."""

    if not isinstance(user_message, str):
        return None

    patterns = {
        "Hindi": r"\bhindi\b|\bbollywood\b",
        "English": r"\benglish\b|\bhollywood\b",
        "Tamil": r"\btamil\b",
        "Telugu": r"\btelugu\b",
        "Malayalam": r"\bmalayalam\b",
        "Kannada": r"\bkannada\b",
        "Korean": r"\bkorean\b",
        "Japanese": r"\bjapanese\b",
        "Spanish": r"\bspanish\b",
        "French": r"\bfrench\b",
    }

    message = user_message.lower()

    for language, pattern in patterns.items():
        if re.search(pattern, message):
            return language

    return None


def detect_current_emotion(user_message: str) -> Optional[str]:
    """
    Detect an explicitly stated current emotion.

    Does not assume that requesting a sad movie means
    the user is personally feeling sad.
    """

    if not isinstance(user_message, str):
        return None

    message = user_message.lower()

    # NEW: Expanded to cover the emotion taxonomy.
    patterns = {
        "sadness": [
            r"\bi feel sad\b",
            r"\bi am sad\b",
            r"\bi'm sad\b",
            r"\bi'm too sad\b",
            r"\bi feel really sad\b",
            r"\bi'm feeling sad\b",
            r"\bi feel down\b",
            r"\bi'm feeling down\b",
            r"\bi feel depressed\b",
        ],
        "happiness": [
            r"\bi feel happy\b",
            r"\bi am happy\b",
            r"\bi'm happy\b",
            r"\bi'm feeling happy\b",
        ],
        "anger": [
            r"\bi feel angry\b",
            r"\bi am angry\b",
            r"\bi'm angry\b",
            r"\bi'm feeling angry\b",
        ],
        "stress": [
            r"\bi feel stressed\b",
            r"\bi am stressed\b",
            r"\bi'm stressed\b",
            r"\bi feel overwhelmed\b",
            r"\bi'm overwhelmed\b",
            r"\bi'm feeling overwhelmed\b",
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
        ],
        "loneliness": [
            r"\bi feel lonely\b",
            r"\bi am lonely\b",
            r"\bi'm lonely\b",
        ],
        "heartbreak": [
            r"\bi am heartbroken\b",
            r"\bi'm heartbroken\b",
            r"\bmy heart is broken\b",
        ],
        "fear": [
            r"\bi feel scared\b",
            r"\bi am scared\b",
            r"\bi'm scared\b",
            r"\bi feel frightened\b",
        ],
        "boredom": [
            r"\bi feel bored\b",
            r"\bi am bored\b",
            r"\bi'm bored\b",
        ],
        "confusion": [
            r"\bi feel confused\b",
            r"\bi am confused\b",
            r"\bi'm confused\b",
        ],
        "frustration": [
            r"\bi feel frustrated\b",
            r"\bi am frustrated\b",
            r"\bi'm frustrated\b",
        ],
        "curiosity": [
            r"\bi feel curious\b",
            r"\bi am curious\b",
            r"\bi'm curious\b",
        ],
        "hope": [
            r"\bi feel hopeful\b",
            r"\bi am hopeful\b",
            r"\bi'm hopeful\b",
        ],
        "confidence": [
            r"\bi feel confident\b",
            r"\bi am confident\b",
            r"\bi'm confident\b",
        ],
        "guilt": [
            r"\bi feel guilty\b",
            r"\bi am guilty\b",
            r"\bi'm guilty\b",
        ],
        "jealousy": [
            r"\bi feel jealous\b",
            r"\bi am jealous\b",
            r"\bi'm jealous\b",
        ],
        "surprise": [
            r"\bi feel surprised\b",
            r"\bi am surprised\b",
            r"\bi'm surprised\b",
        ],
        "disgust": [
            r"\bi feel disgusted\b",
            r"\bi am disgusted\b",
            r"\bi'm disgusted\b",
        ],
    }

    for emotion, emotion_patterns in patterns.items():
        if any(
            re.search(pattern, message)
            for pattern in emotion_patterns
        ):
            return emotion

    return None


def is_preference_correction(user_message: str) -> bool:
    """Check whether the user is correcting an earlier preference."""

    if not isinstance(user_message, str):
        return False

    correction_phrases = [
        "actually",
        "instead",
        "rather",
        "change that",
        "change it",
        "not that",
        "something else",
        "forget that",
        "make it",
    ]

    message = user_message.lower()

    return any(
        phrase in message
        for phrase in correction_phrases
    )


# ============================================================
# 2.1 ADDITIONAL STRUCTURED MOVIE REQUIREMENTS
# ============================================================

def extract_structured_constraints(user_message: str) -> Dict[str, Any]:
    """
    Extract common numeric and metadata constraints directly from text.

    This supplements the existing emotion/LLM extractor. It does not
    replace it, and only returns constraints that are clearly stated.
    """

    if not isinstance(user_message, str):
        return {}

    message = user_message.lower()
    result: Dict[str, Any] = {}

    # Rating constraints.
    rating_range = re.search(
        r"(?:rating|rated)\s*(?:between|from)\s*(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*(\d+(?:\.\d+)?)",
        message,
    )

    if rating_range:
        result["min_rating"] = float(rating_range.group(1))
        result["max_rating"] = float(rating_range.group(2))

    else:
        rating_patterns = [
            (r"(?:rating|rated)\s*(?:above|over|greater than|more than)\s*(\d+(?:\.\d+)?)", "min_rating", "strict"),
            (r"(?:rating|rated)\s*(?:at least|minimum|min(?:imum)?\.?)\s*(\d+(?:\.\d+)?)", "min_rating", "inclusive"),
            (r"(?:rating|rated)\s*(?:below|under|less than)\s*(\d+(?:\.\d+)?)", "max_rating", "strict"),
            (r"(?:rating|rated)\s*(?:at most|maximum|max(?:imum)?\.?)\s*(\d+(?:\.\d+)?)", "max_rating", "inclusive"),
        ]

        for pattern, field, mode in rating_patterns:
            match = re.search(pattern, message)

            if match:
                value = float(match.group(1))

                if mode == "strict":
                    value += (
                        0.000001
                        if field == "min_rating"
                        else -0.000001
                    )

                result[field] = value
                break

    # Runtime constraints.
    runtime_match = re.search(
        r"(?:under|below|less than|shorter than|maximum|max(?:imum)?|at most)\s*(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?)",
        message,
    )

    if runtime_match:
        amount = float(runtime_match.group(1))
        unit = runtime_match.group(2)

        minutes = (
            amount * 60
            if unit.startswith(("h", "hr"))
            else amount
        )

        result["max_runtime"] = (
            int(minutes) if minutes.is_integer() else minutes
        )

    else:
        runtime_match = re.search(
            r"(?:over|above|more than|longer than|at least|minimum|min(?:imum)?)\s*(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?)",
            message,
        )

        if runtime_match:
            amount = float(runtime_match.group(1))
            unit = runtime_match.group(2)

            minutes = (
                amount * 60
                if unit.startswith(("h", "hr"))
                else amount
            )

            result["min_runtime"] = (
                int(minutes) if minutes.is_integer() else minutes
            )

    # Release-year constraints.
    year_range = re.search(
        r"(?:between|from)\s*((?:19|20)\d{2})\s*(?:and|to|-)\s*((?:19|20)\d{2})",
        message,
    )

    if year_range:
        result["min_year"] = int(year_range.group(1))
        result["max_year"] = int(year_range.group(2))

    else:
        after_year = re.search(
            r"(?:after|later than|newer than)\s*((?:19|20)\d{2})",
            message,
        )

        before_year = re.search(
            r"(?:before|earlier than|older than)\s*((?:19|20)\d{2})",
            message,
        )

        since_year = re.search(
            r"(?:since|from)\s*((?:19|20)\d{2})",
            message,
        )

        until_year = re.search(
            r"(?:until|up to|through)\s*((?:19|20)\d{2})",
            message,
        )

        if after_year:
            result["min_year"] = int(after_year.group(1)) + 1

        elif since_year:
            result["min_year"] = int(since_year.group(1))

        if before_year:
            result["max_year"] = int(before_year.group(1)) - 1

        elif until_year:
            result["max_year"] = int(until_year.group(1))

    # Ending preferences.
    if re.search(r"\b(happy|positive|feel[- ]good)\s+ending\b", message):
        result["is_happy_ending"] = True

    elif re.search(r"\b(sad|tragic|unhappy)\s+ending\b", message):
        result["is_happy_ending"] = False

    # Content ratings.
    content_rating_match = re.search(
        r"\b(G|PG|PG-13|R|NC-17|U|UA)\b",
        user_message,
        re.IGNORECASE,
    )

    if content_rating_match:
        result["content_rating"] = content_rating_match.group(1).upper()

    # Streaming providers.
    providers = {
        "netflix": "Netflix",
        "prime video": "Prime Video",
        "amazon prime": "Prime Video",
        "disney+": "Disney+",
        "hotstar": "Disney+ Hotstar",
        "apple tv+": "Apple TV+",
        "hulu": "Hulu",
    }

    requested_providers = [
        provider
        for phrase, provider in providers.items()
        if phrase in message
    ]

    if requested_providers:
        result["streaming_providers"] = list(
            dict.fromkeys(requested_providers)
        )

    return result


# ============================================================
# 3. MERGE CONVERSATION CONTEXT
# ============================================================

def apply_conversation_context(
    extracted_data: Dict[str, Any],
    conversation_context: Optional[Dict[str, Any]],
    user_message: str,
) -> Dict[str, Any]:
    """
    Combine newly extracted preferences with saved context.

    New explicit preferences take priority.
    Preferences not mentioned in the latest message are retained.
    """

    extracted_data = dict(extracted_data)

    if not isinstance(conversation_context, dict):
        conversation_context = {}

    preferences = conversation_context.get("preferences", {})

    if not isinstance(preferences, dict):
        preferences = {}

    correction = is_preference_correction(user_message)

    # --------------------------------------------------------
    # 1. Preserve current mood
    # --------------------------------------------------------

    current_emotion = extracted_data.get("current_emotion")

    if not has_value(current_emotion):
        current_emotion = detect_current_emotion(user_message)

    if not has_value(current_emotion):
        current_emotion = conversation_context.get("current_mood")

    extracted_data["current_emotion"] = current_emotion

    # --------------------------------------------------------
    # 2. Preserve or replace desired experience
    # --------------------------------------------------------

    new_experiences = clean_list(
        extracted_data.get("desired_experiences")
    )

    new_emotions = clean_list(
        extracted_data.get("desired_emotions")
    )

    new_genres = clean_list(
        extracted_data.get("genres")
    )

    if not new_experiences:
        if any("romance" in genre.lower() for genre in new_genres):
            new_experiences = ["romance"]

        elif any("comedy" in genre.lower() for genre in new_genres):
            new_experiences = ["feel_good"]

    # NEW: Support both singular and plural context keys.
    old_experiences = clean_list(
        conversation_context.get(
            "desired_experiences",
            conversation_context.get("desired_experience"),
        )
    )

    old_emotions = clean_list(
        conversation_context.get(
            "desired_emotions",
            conversation_context.get("desired_emotion"),
        )
    )

    if new_experiences or new_emotions:
        # A new explicit emotional request replaces the old one.
        extracted_data["desired_experiences"] = list(
            dict.fromkeys(new_experiences)
        )

        extracted_data["desired_emotions"] = list(
            dict.fromkeys(new_emotions)
        )

    elif not correction:
        # NEW: Retain both emotional experiences and emotions
        # during follow-up messages.
        if old_experiences:
            extracted_data["desired_experiences"] = old_experiences

        if old_emotions:
            extracted_data["desired_emotions"] = old_emotions

    # --------------------------------------------------------
    # 3. Preserve target mood and emotion direction
    # --------------------------------------------------------

    if not has_value(extracted_data.get("target_emotion")):
        extracted_data["target_emotion"] = (
            conversation_context.get("target_mood")
        )

    if not has_value(extracted_data.get("emotion_direction")):
        extracted_data["emotion_direction"] = (
            conversation_context.get("emotion_direction")
        )

    # --------------------------------------------------------
    # 4. Preserve or update genres
    # --------------------------------------------------------

    if new_genres:
        if correction:
            extracted_data["genres"] = list(
                dict.fromkeys(new_genres)
            )

        else:
            old_genres = clean_list(
                preferences.get("genres")
            )

            extracted_data["genres"] = list(
                dict.fromkeys(old_genres + new_genres)
            )

    else:
        extracted_data["genres"] = clean_list(
            preferences.get("genres")
        )

    # --------------------------------------------------------
    # 5. Preserve or update language
    # --------------------------------------------------------

    language = extracted_data.get("language")

    if not has_value(language):
        language = detect_language(user_message)

    if not has_value(language):
        language = preferences.get("language")

    extracted_data["language"] = language

    # --------------------------------------------------------
    # 6. Preserve other movie preferences
    # --------------------------------------------------------

    list_fields = [
        "story_preferences",
        "avoid",
        "themes",
        "keywords",
        "streaming_providers",
    ]

    scalar_fields = [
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
        "is_happy_ending",
        "intensity",
        "movie_title_query",
    ]

    for field in list_fields:
        new_values = clean_list(extracted_data.get(field))
        old_values = clean_list(preferences.get(field))

        if new_values:
            if correction:
                extracted_data[field] = list(
                    dict.fromkeys(new_values)
                )

            else:
                extracted_data[field] = list(
                    dict.fromkeys(old_values + new_values)
                )

        else:
            extracted_data[field] = old_values

    for field in scalar_fields:
        new_value = extracted_data.get(field)

        if has_value(new_value):
            continue

        extracted_data[field] = preferences.get(field)

    return extracted_data


# ============================================================
# 4. PARSE USER QUERY
# ============================================================

def parse_user_query(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Main query parsing pipeline.

    1. Extract emotional and movie preferences.
    2. Apply saved conversation context.
    3. Classify the combined request.
    4. Build the emotional recommendation strategy.
    5. Map emotional preferences to movie tags.
    6. Return a structured query.
    """

    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("User message cannot be empty.")

    user_message = user_message.strip()

    # Step 1: Extract the latest message.
    extracted_data = extract_emotion_and_intent(
        user_message=user_message,
        conversation_context=conversation_context,
    )

    if not isinstance(extracted_data, dict):
        extracted_data = {}

    # Supplement AI extraction with clear numeric and metadata constraints.
    deterministic_constraints = extract_structured_constraints(
        user_message
    )

    for field, value in deterministic_constraints.items():
        if not has_value(extracted_data.get(field)):
            extracted_data[field] = value

    # Keep a separate copy of preferences explicitly extracted
    # from the current message.
    latest_extraction = dict(extracted_data)

    # Detect explicitly requested language.
    explicit_language = detect_language(user_message)

    if explicit_language:
        latest_extraction["language"] = explicit_language
        extracted_data["language"] = explicit_language

    # Step 2: Apply saved conversation preferences.
    extracted_data = apply_conversation_context(
        extracted_data=extracted_data,
        conversation_context=conversation_context,
        user_message=user_message,
    )

    # --------------------------------------------------------
    # NEW: Correct an incomplete general intent when the
    # extracted preferences clearly identify a movie request.
    # --------------------------------------------------------

    current_emotion = extracted_data.get("current_emotion")
    desired_emotions = clean_list(
        extracted_data.get("desired_emotions")
    )
    desired_experiences = clean_list(
        extracted_data.get("desired_experiences")
    )
    genres = clean_list(extracted_data.get("genres"))
    story_preferences = clean_list(
        extracted_data.get("story_preferences")
    )

    if extracted_data.get("intent") == "general_conversation":

        if desired_emotions or desired_experiences:
            direction = extracted_data.get("emotion_direction")

            if current_emotion and direction in (
                "CHANGE",
                "INTENSIFY",
            ):
                extracted_data["intent"] = "mood_transformation"

            else:
                extracted_data["intent"] = (
                    "emotion_based_recommendation"
                )

        elif genres:
            extracted_data["intent"] = (
                "genre_based_recommendation"
            )

        elif story_preferences:
            extracted_data["intent"] = (
                "story_based_recommendation"
            )

    # Step 3: Classify the combined request.
    classification = classify_emotion_request(
        extracted_data
    )

    if not isinstance(classification, dict):
        classification = {}

    # Step 4: Build mood strategy.
    mood_strategy = build_mood_strategy(
        classification
    )

    if not isinstance(mood_strategy, dict):
        mood_strategy = {}

    # Step 5: Map emotional preferences.
    emotion_mapping = map_user_preferences(
        classification
    )

    if not isinstance(emotion_mapping, dict):
        emotion_mapping = {}

    # Step 6: Create structured query.
    query = get_default_query()

    query.update({
        "intent": extracted_data.get(
            "intent",
            "general_conversation",
        ),
        "request_type": classification.get(
            "request_type",
            "general",
        ),
        "current_emotion": extracted_data.get(
            "current_emotion"
        ),
        "desired_emotions": clean_list(
            extracted_data.get("desired_emotions")
        ),
        "desired_experiences": clean_list(
            extracted_data.get("desired_experiences")
        ),
        "target_emotion": extracted_data.get(
            "target_emotion"
        ),
        "emotion_direction": extracted_data.get(
            "emotion_direction"
        ),
        "recommendation_strategy": mood_strategy.get(
            "strategy",
            "general_recommendation",
        ),
        "genres": clean_list(
            extracted_data.get("genres")
        ),
        "language": extracted_data.get("language"),
        "story_preferences": clean_list(
            extracted_data.get("story_preferences")
        ),
        "ending_preference": extracted_data.get(
            "ending_preference",
            "any",
        ) or "any",
        "duration_preference": extracted_data.get(
            "duration_preference"
        ),
        "release_year": extracted_data.get(
            "release_year"
        ),
        "min_year": extracted_data.get("min_year"),
        "max_year": extracted_data.get("max_year"),
        "min_rating": extracted_data.get("min_rating"),
        "max_rating": extracted_data.get("max_rating"),
        "min_runtime": extracted_data.get("min_runtime"),
        "max_runtime": extracted_data.get("max_runtime"),
        "content_rating": extracted_data.get("content_rating"),
        "themes": clean_list(extracted_data.get("themes")),
        "keywords": clean_list(extracted_data.get("keywords")),
        "streaming_providers": clean_list(
            extracted_data.get("streaming_providers")
        ),
        "is_happy_ending": extracted_data.get("is_happy_ending"),
        "avoid": clean_list(
            extracted_data.get("avoid")
        ),
        "movie_title_query": extracted_data.get(
            "movie_title_query"
        ),
        "needs_clarification": (
            classification.get("needs_clarification", False)
            or mood_strategy.get("needs_clarification", False)
        ),
        "clarification_question": (
            mood_strategy.get("clarification_question")
            or classification.get("clarification_question")
        ),
        "emotion_mapping": emotion_mapping,
        "mood_strategy": mood_strategy,
        "raw_extraction": extracted_data,
        "latest_extraction": latest_extraction,
        "classification": classification,
    })

    return query


# ============================================================
# 5. CHECK QUERY TYPE
# ============================================================

def is_movie_title_query(
    query: Dict[str, Any],
) -> bool:
    """Check whether the user is searching for a movie title."""

    if not isinstance(query, dict):
        return False

    return (
        query.get("request_type") == "movie_title_search"
        and bool(query.get("movie_title_query"))
    )


def is_recommendation_query(
    query: Dict[str, Any],
) -> bool:
    """Check whether the user wants movie recommendations."""

    if not isinstance(query, dict):
        return False

    request_type = query.get("request_type")

    return request_type in [
        "emotion_based",
        "mood_transformation",
        "story_based",
        "genre_based",
        "mixed_emotion",
    ]


# ============================================================
# 6. GET QUERY SUMMARY
# ============================================================

def get_query_summary(
    query: Dict[str, Any],
) -> Dict[str, Any]:
    """Return the important fields needed by downstream services."""

    if not isinstance(query, dict):
        raise ValueError("Query must be a dictionary.")

    return {
        "intent": query.get("intent"),
        "request_type": query.get("request_type"),
        "current_emotion": query.get("current_emotion"),
        "desired_emotions": clean_list(
            query.get("desired_emotions")
        ),
        "desired_experiences": clean_list(
            query.get("desired_experiences")
        ),
        "recommendation_strategy": query.get(
            "recommendation_strategy"
        ),
        "genres": clean_list(query.get("genres")),
        "language": query.get("language"),
        "min_year": query.get("min_year"),
        "max_year": query.get("max_year"),
        "min_rating": query.get("min_rating"),
        "max_rating": query.get("max_rating"),
        "min_runtime": query.get("min_runtime"),
        "max_runtime": query.get("max_runtime"),
        "content_rating": query.get("content_rating"),
        "themes": clean_list(query.get("themes")),
        "keywords": clean_list(query.get("keywords")),
        "streaming_providers": clean_list(
            query.get("streaming_providers")
        ),
        "is_happy_ending": query.get("is_happy_ending"),
        "ending_preference": query.get("ending_preference"),
        "movie_title_query": query.get("movie_title_query"),
        "needs_clarification": query.get(
            "needs_clarification",
            False,
        ),
    }
