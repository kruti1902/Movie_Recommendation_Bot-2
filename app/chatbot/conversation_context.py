
"""
FeelFlix - Conversation Context Manager

Maintains conversation preferences while preventing unrelated old filters
from contaminating new movie searches.

Features:
- Separates current emotions from desired movie experiences.
- Preserves relevant preferences for follow-up queries.
- Resets search-specific preferences for independent new requests.
- Supports corrections and preference replacements.
- Supports multiple emotions and experiences.
- Maintains conversation history and clarification state.
"""

from copy import deepcopy
from datetime import datetime
import re


# ============================================================
# 1. FIELD CONFIGURATION
# ============================================================

LIST_PREFERENCE_FIELDS = {
    "genres",
    "story_preferences",
    "themes",
    "keywords",
    "streaming_providers",
    "avoid",
}

STRUCTURED_PREFERENCE_FIELDS = {
    "content_safety",
}

SCALAR_PREFERENCE_FIELDS = {
    "language",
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
}

ALL_PREFERENCE_FIELDS = (
    LIST_PREFERENCE_FIELDS
    | SCALAR_PREFERENCE_FIELDS
    | STRUCTURED_PREFERENCE_FIELDS
)

# Search preferences are cleared for an independent new request.
# They are preserved for relevant follow-ups.
REQUEST_SCOPED_FIELDS = ALL_PREFERENCE_FIELDS

# These phrases generally indicate that the user is continuing
# or refining the previous request rather than starting a new one.
FOLLOW_UP_PATTERNS = [
    r"\bshow me more\b",
    r"\bmore movies\b",
    r"\bmore like these\b",
    r"\bmore like that\b",
    r"\bsimilar movies\b",
    r"\bsomething similar\b",
    r"\banother one\b",
    r"\banother movie\b",
    r"\bnext one\b",
    r"\bfirst one\b",
    r"\bsecond one\b",
    r"\bthird one\b",
    r"\blast one\b",
    r"\bthat movie\b",
    r"\bthis movie\b",
    r"\btell me more\b",
    r"\bwhy this movie\b",
    r"\bwhat about\b",
    r"\bhow about\b",
    r"\bonly\b",
    r"\bwithout\b",
    r"\bexcept\b",
    r"\binstead\b",
    r"\brather\b",
    r"\bchange that\b",
    r"\bchange it\b",
    r"\bmake it\b",
    r"\bactually\b",
    r"\bi meant\b",
    r"\bno,?\s+i want\b",
    r"\bforget that\b",
    r"\bnot that\b",
    r"\bki jagah\b",
    r"\buski jagah\b",
    r"\biske bajay\b",
    r"\bchange karo\b",
    r"^aur\s+dikhao\b",
    r"\baur batao\b",
    r"\baur movies\b",
    r"\baur dikhao\b",
    r"\bsame type\b",
    r"\bsame genre\b",
    r"\bsame language\b",
    r"\bmore\b",
]

# Strong indicators that a message is an independent new request.
NEW_REQUEST_PATTERNS = [
    r"\brecommend\b",
    r"\bsuggest\b",
    r"\bshow me\b",
    r"\bfind me\b",
    r"\bfind movies\b",
    r"\bfind films\b",
    r"\bsearch movies\b",
    r"\bsearch for movies\b",
    r"\bshow movies\b",
    r"\bmovies about\b",
    r"\bfilms about\b",
    r"\bmovie about\b",
    r"\bmovies related to\b",
    r"\bfilms related to\b",
    r"\bi want to watch\b",
    r"\bi want movies\b",
    r"\bmovies that\b",
    r"\bmovies which\b",
    r"\bmovie recommendations\b",
    r"\bgive me movies\b",
    r"\blooking for movies\b",
    r"\bsearch for\b",
    r"\bfilm recommendations\b",
    r"^(?:mujhe\s+)?kuch\s+.+\s+dikhao$",
]


# ============================================================
# 2. DEFAULT CONVERSATION CONTEXT
# ============================================================

def create_conversation_context():
    """Create a fresh conversation context."""

    now = datetime.now().isoformat()

    return {
        "current_mood": None,
        "current_emotion": None,
        "current_emotions": [],

        "desired_emotions": [],
        "desired_experiences": [],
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
            "content_safety": {
                "strict": False,
                "exclude": [],
            },
            "intensity": None,
            "movie_title_query": None,
        },

        "pending_clarification": None,
        "last_assistant_question": None,

        "last_recommendation_ids": [],
        "last_recommendation_titles": [],
        "last_recommendation_movies": [],
        "selected_movie": None,
        "shown_movie_ids": [],
        "shown_movie_titles": [],

        "last_user_message": None,
        "last_query_type": None,

        "conversation_history": [],

        "created_at": now,
        "updated_at": now,
    }


# ============================================================
# 3. VALUE HELPERS
# ============================================================

def _has_value(value):
    """Check whether a value contains useful information."""

    if value is None:
        return False

    if isinstance(value, str):
        return bool(value.strip())

    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)

    return True


def _to_list(value):
    """Normalize strings and collections into lists."""

    if not _has_value(value):
        return []

    if isinstance(value, str):
        values = re.split(r"[,|]", value)

        return [
            item.strip()
            for item in values
            if item.strip()
        ]

    if isinstance(value, (list, tuple, set)):
        return [
            item
            for item in value
            if _has_value(item)
        ]

    return [value]


def _normalize_for_comparison(value):
    """Create a comparison-friendly representation."""

    if isinstance(value, str):
        return value.strip().casefold()

    return str(value).strip().casefold()


def _unique_list(values):
    """Remove duplicate values while preserving order."""

    result = []
    seen = set()

    for value in _to_list(values):
        key = _normalize_for_comparison(value)

        if key not in seen:
            seen.add(key)
            result.append(value)

    return result


def _merge_list(old_value, new_value):
    """Merge lists without case-insensitive duplicates."""

    return _unique_list(
        _to_list(old_value) + _to_list(new_value)
    )


def _clear_request_preferences(preferences):
    """Clear all request-specific search preferences."""

    for field in REQUEST_SCOPED_FIELDS:
        if field in LIST_PREFERENCE_FIELDS:
            preferences[field] = []
        elif field in STRUCTURED_PREFERENCE_FIELDS:
            preferences[field] = {
                "strict": False,
                "exclude": [],
            }
        else:
            preferences[field] = None


def _clear_emotional_context(context):
    """Clear current and desired emotional context."""

    context["current_mood"] = None
    context["current_emotion"] = None
    context["current_emotions"] = []

    context["desired_emotions"] = []
    context["desired_experiences"] = []
    context["desired_experience"] = []

    context["target_mood"] = None
    context["emotion_direction"] = None


# ============================================================
# 4. EXTRACTION HELPERS
# ============================================================

def _get_extraction(parsed_query):
    """Get extraction data from wrapped or direct dictionaries."""

    if not isinstance(parsed_query, dict):
        return {}

    for key in (
        "raw_extraction",
        "extraction",
        "extracted_data",
    ):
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


def _initialize_context_fields(context):
    """Add missing fields to older conversation contexts."""

    defaults = create_conversation_context()

    for key, value in defaults.items():
        if key not in context:
            context[key] = deepcopy(value)

    if not isinstance(context.get("preferences"), dict):
        context["preferences"] = {}

    for key, value in defaults["preferences"].items():
        context["preferences"].setdefault(
            key,
            deepcopy(value),
        )

    if not isinstance(context.get("conversation_history"), list):
        context["conversation_history"] = []

    for field in (
        "last_recommendation_ids",
        "last_recommendation_titles",
        "last_recommendation_movies",
        "shown_movie_ids",
        "shown_movie_titles",
    ):
        if not isinstance(context.get(field), list):
            context[field] = []

    return context


# ============================================================
# 5. MESSAGE CLASSIFICATION
# ============================================================

def _is_preference_correction(user_message):
    """Detect explicit preference corrections."""

    if not isinstance(user_message, str):
        return False

    patterns = [
        r"\bactually\b",
        r"\binstead\b",
        r"\brather\b",
        r"\bchange that\b",
        r"\bchange it\b",
        r"\bnot that\b",
        r"\bsomething else\b",
        r"\bforget that\b",
        r"\bmake it\b",
        r"\bi meant\b",
        r"\bno,?\s+i want\b",
        r"\bno,?\s+make it\b",
        r"\bnahi,?\s*(?:mujhe|main)\b",
        r"\buski jagah\b",
        r"\biske bajay\b",
        r"\bki jagah\b",
        r"\bchange karo\b",
    ]

    message = user_message.lower()

    return any(
        re.search(pattern, message)
        for pattern in patterns
    )


def _is_follow_up_message(user_message):
    """Detect a message that continues the previous request."""

    if not isinstance(user_message, str):
        return False

    message = user_message.lower().strip()

    if not message:
        return False

    return any(
        re.search(pattern, message)
        for pattern in FOLLOW_UP_PATTERNS
    )


def _is_new_independent_request(user_message, context):
    """
    Decide whether a message starts a completely new search.

    Short refinements and explicit follow-ups preserve context.
    A new standalone recommendation request clears old filters.
    """

    if not isinstance(user_message, str):
        return False

    message = user_message.lower().strip()

    if not message:
        return False

    if not context.get("conversation_history"):
        return False

    # Explicit corrections and refinements preserve other preferences.
    if _is_preference_correction(message):
        return False

    if _is_follow_up_message(message):
        return False

    # A standalone recommendation request is generally a new search.
    has_new_request_language = any(
        re.search(pattern, message)
        for pattern in NEW_REQUEST_PATTERNS
    )

    if has_new_request_language:
        return True

    # A sufficiently complete sentence can be a new request even
    # without using the word recommend or suggest.
    word_count = len(message.split())

    if word_count >= 6:
        previous_message = (
            context.get("last_user_message") or ""
        ).lower()

        # Avoid clearing context for a short answer to a clarification.
        if context.get("pending_clarification"):
            return False

        # If the user repeats the same request, treat it as a new search.
        if message != previous_message:
            return True

    return False


# ============================================================
# 6. CURRENT EMOTION DETECTION
# ============================================================

def _detect_current_moods(user_message):
    """Detect explicitly stated current emotions."""

    if not isinstance(user_message, str):
        return []

    message = user_message.lower()

    patterns = {
        "sadness": [
            r"\bi feel sad\b",
            r"\bi am sad\b",
            r"\bi'm sad\b",
            r"\bi'm feeling sad\b",
            r"\bi feel depressed\b",
            r"\bi'm feeling low\b",
            r"\bi feel low\b",
            r"\bi feel heartbroken\b",
            r"\bi'm heartbroken\b",
            r"\bmujhe udaas lag raha hai\b",
            r"\bmain udaas hoon\b",
            r"\bmann udaas hai\b",
            r"\bdil udaas hai\b",
            r"\bmain dukhi hoon\b",
            r"\bmujhe bura lag raha hai\b",
        ],

        "happiness": [
            r"\bi feel happy\b",
            r"\bi am happy\b",
            r"\bi'm happy\b",
            r"\bi feel joyful\b",
            r"\bi'm feeling great\b",
            r"\bmain khush hoon\b",
            r"\bmujhe khushi ho rahi hai\b",
            r"\bmera mood achha hai\b",
            r"\bmann khush hai\b",
        ],

        "anger": [
            r"\bi feel angry\b",
            r"\bi am angry\b",
            r"\bi'm angry\b",
            r"\bi feel irritated\b",
            r"\bi'm frustrated\b",
            r"\bmujhe gussa aa raha hai\b",
            r"\bmain gusse mein hoon\b",
            r"\bmujhe gussa hai\b",
            r"\bmain naraz hoon\b",
        ],

        "stress": [
            r"\bi feel stressed\b",
            r"\bi am stressed\b",
            r"\bi'm stressed\b",
            r"\bi feel overwhelmed\b",
            r"\bi'm overwhelmed\b",
            r"\bmujhe tension hai\b",
            r"\bmain pareshan hoon\b",
            r"\bbahut pressure hai\b",
        ],

        "anxiety": [
            r"\bi feel anxious\b",
            r"\bi am anxious\b",
            r"\bi'm anxious\b",
            r"\bi feel nervous\b",
            r"\bi'm nervous\b",
            r"\bi feel worried\b",
        ],

        "loneliness": [
            r"\bi feel lonely\b",
            r"\bi am lonely\b",
            r"\bi'm lonely\b",
            r"\bi feel alone\b",
            r"\bmain akela hoon\b",
            r"\bmain akeli hoon\b",
            r"\bmujhe akela lag raha hai\b",
            r"\bmain tanha hoon\b",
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

        "fear": [
            r"\bi feel scared\b",
            r"\bi am scared\b",
            r"\bi'm scared\b",
            r"\bi feel afraid\b",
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

        "heartbreak": [
            r"\bmy heart is broken\b",
            r"\bdil toot gaya\b",
            r"\bdil tut gaya\b",
            r"\bmera dil toot gaya\b",
            r"\bmera breakup hua hai\b",
        ],
    }

    detected = []

    for emotion, emotion_patterns in patterns.items():
        if any(
            re.search(pattern, message)
            for pattern in emotion_patterns
        ):
            detected.append(emotion)

    return detected


def _detect_current_mood(user_message):
    """Return the first detected current emotion."""

    emotions = _detect_current_moods(user_message)

    return emotions[0] if emotions else None


# ============================================================
# 7. LANGUAGE DETECTION
# ============================================================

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
        "Chinese": [r"\bchinese\b", r"\bmandarin\b"],
        "German": [r"\bgerman\b"],
        "Italian": [r"\bitalian\b"],
        "Russian": [r"\brussian\b"],
        "Portuguese": [r"\bportuguese\b"],
        "Bengali": [r"\bbengali\b", r"\bbangla\b"],
        "Marathi": [r"\bmarathi\b"],
        "Arabic": [r"\barabic\b"],
        "Turkish": [r"\bturkish\b"],
    }

    for language, patterns in language_patterns.items():
        if any(
            re.search(pattern, message)
            for pattern in patterns
        ):
            return language

    return None


# ============================================================
# 8. CONTEXT UPDATE
# ============================================================

def update_conversation_context(
    context,
    parsed_query,
    user_message=None,
):
    """
    Update conversation context from a newly parsed message.

    Independent new requests:
        Clear old search-specific preferences.

    Follow-up requests:
        Preserve relevant previous preferences.

    Corrections:
        Replace explicitly corrected preferences.
    """

    if not isinstance(context, dict):
        context = create_conversation_context()

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    context = _initialize_context_fields(context)

    extraction = _get_extraction(parsed_query)
    preferences = context["preferences"]

    correction = _is_preference_correction(user_message)

    is_new_request = _is_new_independent_request(
        user_message,
        context,
    )

    # --------------------------------------------------------
    # 1. RESET OLD SEARCH PREFERENCES WHEN NEEDED
    # --------------------------------------------------------

    if is_new_request:
        _clear_request_preferences(preferences)
        _clear_emotional_context(context)

        context["pending_clarification"] = None
        context["last_assistant_question"] = None

        # Preserve recommendation history across independent searches
        # to avoid showing the same movies again in this conversation.

    # --------------------------------------------------------
    # 2. CURRENT EMOTIONS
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
        current_emotions = _unique_list(current_emotions)

        if correction or is_new_request:
            context["current_emotions"] = current_emotions
        else:
            context["current_emotions"] = _merge_list(
                context.get("current_emotions", []),
                current_emotions,
            )

        context["current_emotion"] = (
            context["current_emotions"][0]
        )

        context["current_mood"] = (
            context["current_emotions"][0]
        )

    # --------------------------------------------------------
    # 3. DESIRED EMOTIONS
    # --------------------------------------------------------

    desired_emotions = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "desired_emotions",
        )
    )

    if desired_emotions:
        desired_emotions = _unique_list(desired_emotions)

        if correction or is_new_request:
            context["desired_emotions"] = desired_emotions
        else:
            context["desired_emotions"] = _merge_list(
                context.get("desired_emotions", []),
                desired_emotions,
            )

    # --------------------------------------------------------
    # 4. DESIRED MOVIE EXPERIENCES
    # --------------------------------------------------------

    desired_experiences = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "desired_experiences",
            "desired_experience",
        )
    )

    if desired_experiences:
        desired_experiences = _unique_list(
            desired_experiences
        )

        if correction or is_new_request:
            context["desired_experiences"] = (
                desired_experiences
            )
        else:
            context["desired_experiences"] = _merge_list(
                context.get("desired_experiences", []),
                desired_experiences,
            )

        context["desired_experience"] = list(
            context["desired_experiences"]
        )

    # --------------------------------------------------------
    # 5. TARGET MOOD AND EMOTION DIRECTION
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
    # 6. GENRES
    # --------------------------------------------------------

    new_genres = _to_list(
        _get_value(
            extraction,
            parsed_query,
            "genres",
        )
    )

    if new_genres:
        if correction or is_new_request:
            preferences["genres"] = _unique_list(new_genres)
        else:
            preferences["genres"] = _merge_list(
                preferences.get("genres", []),
                new_genres,
            )

    # --------------------------------------------------------
    # 7. LANGUAGE
    # --------------------------------------------------------

    language = _get_value(
        extraction,
        parsed_query,
        "language",
    )

    explicit_language = _detect_language(user_message)

    if explicit_language:
        language = explicit_language

    if _has_value(language):
        preferences["language"] = deepcopy(language)

    # --------------------------------------------------------
    # 8. OTHER MOVIE PREFERENCES
    # --------------------------------------------------------

    for field in ALL_PREFERENCE_FIELDS:

        if field in ("genres", "language"):
            continue

        new_value = _get_value(
            extraction,
            parsed_query,
            field,
        )

        if not _has_value(new_value):
            continue

        if field in STRUCTURED_PREFERENCE_FIELDS:
            if not isinstance(new_value, dict):
                continue

            new_exclusions = _unique_list(
                new_value.get("exclude", [])
            )
            new_strict = (
                new_value.get("strict") is True
                and bool(new_exclusions)
            )

            if new_strict:
                old_safety = preferences.get(field, {})
                old_exclusions = (
                    _unique_list(old_safety.get("exclude", []))
                    if isinstance(old_safety, dict)
                    else []
                )

                exclusions = (
                    new_exclusions
                    if correction or is_new_request
                    else _merge_list(old_exclusions, new_exclusions)
                )

                preferences[field] = {
                    "strict": bool(exclusions),
                    "exclude": exclusions,
                }

            elif correction or is_new_request:
                preferences[field] = {
                    "strict": False,
                    "exclude": [],
                }

        elif field in LIST_PREFERENCE_FIELDS:

            if correction or is_new_request:
                preferences[field] = _unique_list(new_value)
            else:
                preferences[field] = _merge_list(
                    preferences.get(field, []),
                    new_value,
                )

        elif field in SCALAR_PREFERENCE_FIELDS:
            # Explicitly supplied scalar values replace old values.
            preferences[field] = deepcopy(new_value)

    # --------------------------------------------------------
    # 9. CLARIFICATION STATE
    # --------------------------------------------------------

    needs_clarification = parsed_query.get(
        "needs_clarification",
        False,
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
    # 10. HISTORY
    # --------------------------------------------------------

    if user_message:
        context["conversation_history"].append({
            "role": "user",
            "message": user_message,
            "timestamp": datetime.now().isoformat(),
        })

        context["last_user_message"] = user_message

    # --------------------------------------------------------
    # 11. UPDATE TIMESTAMP
    # --------------------------------------------------------

    context["updated_at"] = datetime.now().isoformat()

    return context


# ============================================================
# 9. ASSISTANT MESSAGE HISTORY
# ============================================================


def add_user_message(context, user_message):
    """Save a user message without changing conversation preferences."""

    if not isinstance(context, dict):
        context = create_conversation_context()

    context = _initialize_context_fields(context)

    if isinstance(user_message, str) and user_message.strip():
        context["conversation_history"].append({
            "role": "user",
            "message": user_message.strip(),
            "timestamp": datetime.now().isoformat(),
        })
        context["last_user_message"] = user_message.strip()

    context["updated_at"] = datetime.now().isoformat()

    return context


def add_assistant_message(context, assistant_message):
    """Save FeelFlix's response in conversation history."""

    if not isinstance(context, dict):
        context = create_conversation_context()

    context = _initialize_context_fields(context)

    if assistant_message:
        context["conversation_history"].append({
            "role": "assistant",
            "message": assistant_message,
            "timestamp": datetime.now().isoformat(),
        })

    context["updated_at"] = datetime.now().isoformat()

    return context


# ============================================================
# 10. RECOMMENDATION HISTORY
# ============================================================

def update_recommendation_history(
    context,
    movie_ids=None,
    movie_titles=None,
    movies=None,
):
    """
    Store recently recommended movies.

    This records recommendation history for future duplicate
    prevention. Retrieval and ranking must still use these IDs
    to actually exclude previously shown movies.
    """

    if not isinstance(context, dict):
        context = create_conversation_context()

    context = _initialize_context_fields(context)

    movie_ids = _to_list(movie_ids)
    movie_titles = _to_list(movie_titles)

    context["last_recommendation_ids"] = list(movie_ids)
    context["last_recommendation_titles"] = list(movie_titles)

    if movies is not None:
        # A new recommendation batch invalidates the previous selection.
        context["selected_movie"] = None

        context["last_recommendation_movies"] = [
            {
                "id": movie.get("id"),
                "title": movie.get("title"),
                "release_year": movie.get("release_year"),
            }
            for movie in movies
            if isinstance(movie, dict)
        ]

    context["shown_movie_ids"] = _unique_list(
        context.get("shown_movie_ids", []) + movie_ids
    )

    context["shown_movie_titles"] = _unique_list(
        context.get("shown_movie_titles", []) + movie_titles
    )

    context["updated_at"] = datetime.now().isoformat()

    return context


def select_recommended_movie(context, position=None, movie_id=None):
    """Remember a movie explicitly selected from recent recommendations."""

    if not isinstance(context, dict):
        context = create_conversation_context()

    context = _initialize_context_fields(context)
    movies = context["last_recommendation_movies"]

    selected = None

    if position is not None:
        try:
            index = int(position) - 1
            if 0 <= index < len(movies):
                selected = movies[index]
        except (TypeError, ValueError):
            selected = None

    elif movie_id is not None:
        selected = next(
            (movie for movie in movies if str(movie.get("id")) == str(movie_id)),
            None,
        )

    if selected is not None:
        context["selected_movie"] = dict(selected)
        context["updated_at"] = datetime.now().isoformat()

    return context


# ============================================================
# 11. CONVERSATION SUMMARY
# ============================================================

def get_conversation_summary(context):
    """Return the important remembered preferences."""

    if not isinstance(context, dict):
        context = create_conversation_context()

    context = _initialize_context_fields(context)

    preferences = context["preferences"]

    return {
        "current_mood": context.get("current_mood"),

        "current_emotion": context.get("current_emotion"),

        "current_emotions": deepcopy(
            context.get("current_emotions", [])
        ),

        "desired_emotions": deepcopy(
            context.get("desired_emotions", [])
        ),

        "desired_experiences": deepcopy(
            context.get("desired_experiences", [])
        ),

        "desired_experience": deepcopy(
            context.get("desired_experience", [])
        ),

        "target_mood": context.get("target_mood"),

        "emotion_direction": context.get(
            "emotion_direction"
        ),

        "pending_clarification": context.get(
            "pending_clarification"
        ),

        "last_assistant_question": context.get(
            "last_assistant_question"
        ),

        "preferences": deepcopy(preferences),

        "last_recommendation_ids": deepcopy(
            context.get("last_recommendation_ids", [])
        ),

        "last_recommendation_titles": deepcopy(
            context.get("last_recommendation_titles", [])
        ),

        "last_recommendation_movies": deepcopy(
            context.get("last_recommendation_movies", [])
        ),

        "selected_movie": deepcopy(
            context.get("selected_movie")
        ),

        "shown_movie_ids": deepcopy(
            context.get("shown_movie_ids", [])
        ),

        "shown_movie_titles": deepcopy(
            context.get("shown_movie_titles", [])
        ),

        "total_messages": len(
            context.get("conversation_history", [])
        ),
    }


# ============================================================
# 12. RESET CONVERSATION
# ============================================================

def reset_conversation_context():
    """Start a completely new conversation."""

    return create_conversation_context()
