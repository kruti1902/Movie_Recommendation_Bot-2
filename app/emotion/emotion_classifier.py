from typing import Any, Dict, List, Optional

from app.emotion.emotion_taxonomy import (
    PRIMARY_EMOTIONS,
    EMOTIONAL_EXPERIENCES,
    EMOTION_DIRECTIONS,
    USER_INTENTS,
)


# ============================================================
# 1. DEFAULT CLASSIFICATION
# ============================================================

def get_default_classification() -> Dict[str, Any]:
    """
    Return the default classification structure.
    """

    return {
        "request_type": "general",
        "intent": "general_conversation",
        "current_emotion": None,
        "current_emotions": [],
        "desired_emotions": [],
        "desired_experiences": [],
        "target_emotion": None,
        "emotion_direction": None,
        "recommendation_strategy": "general_recommendation",
        "needs_clarification": False,
        "clarification_question": None,
    }


# ============================================================
# 2. VALIDATE INPUT
# ============================================================

def validate_input(
    extracted_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Ensure that the extractor output is a dictionary.
    """

    if not isinstance(extracted_data, dict):
        raise ValueError(
            "Emotion extraction result must be a dictionary."
        )

    return extracted_data


# ============================================================
# 3. CLASSIFY REQUEST TYPE
# ============================================================

def classify_request_type(
    intent: str,
    movie_title_query: Optional[str],
    desired_emotions: List[str],
    desired_experiences: List[str],
    current_emotion: Optional[str] = None,
    current_emotions: Optional[List[str]] = None,
) -> str:
    """
    Identify the main type of user request.

    This separates movie searches from emotional requests.
    """

    # Explicit general conversation must not become a recommendation
    # merely because inherited emotional preferences are present.
    if intent == "general_conversation":
        return "general"

    # Keep general database searches separate from title lookups.
    if intent == "movie_search":
        return "movie_search"

    if intent == "movie_details":
        return "movie_title_search"

    if intent == "movie_comparison":
        return "movie_comparison"

    if intent == "mixed_emotion_recommendation":
        return "mixed_emotion"

    if intent == "mood_transformation":
        return "mood_transformation"

    if intent == "emotion_based_recommendation":
        return "emotion_based"

    if intent == "story_based_recommendation":
        return "story_based"

    if intent == "genre_based_recommendation":
        return "genre_based"

    # A title query is a movie lookup when the user has not
    # also expressed emotional recommendation preferences.
    if movie_title_query and not (
        desired_emotions or desired_experiences
    ):
        return "movie_title_search"

    if desired_emotions or desired_experiences:
        return "emotion_based"

    # Current emotion alone does not mean the user has
    # requested a movie recommendation.
    if intent == "general_conversation":
        return "general"

    return "general"


# ============================================================
# 4. DETERMINE RECOMMENDATION STRATEGY
# ============================================================

def determine_recommendation_strategy(
    direction: Optional[str],
    desired_emotions: List[str],
    desired_experiences: List[str],
    intent: str,
) -> str:
    """
    Convert emotional direction into a recommendation strategy.

    The function does not guess a desired emotion.
    It uses the information extracted from the user message.
    """

    # Preserve explicit movie operations. An old conversation
    # emotion direction must not turn a title search into a
    # mood-transformation recommendation.
    if intent == "movie_search":
        return "search_movies"

    if intent == "movie_details":
        return "show_movie_details"

    if intent == "movie_comparison":
        return "compare_movies"

    if intent == "genre_based_recommendation":
        return "match_genre_preferences"

    if intent == "story_based_recommendation":
        return "match_story_preferences"

    # Emotional direction is meaningful for recommendation
    # strategy only when a desired emotional outcome exists.
    has_desired_outcome = bool(
        desired_emotions or desired_experiences
    )

    if has_desired_outcome:
        if direction == "CHANGE":
            return "change_current_mood"

        if direction == "MATCH":
            return "match_desired_emotion"

        if direction == "INTENSIFY":
            return "intensify_current_emotion"

        if direction == "MAINTAIN":
            return "maintain_current_mood"

        if direction == "EXPLORE":
            return "explore_emotional_experience"

        if direction == "ESCAPE":
            return "provide_escapist_entertainment"

    if desired_experiences:
        return "match_desired_experience"

    if desired_emotions:
        return "match_desired_emotion"

    return "general_recommendation"


# ============================================================
# 5. CLASSIFY EMOTIONAL REQUEST
# ============================================================

def classify_emotion_request(
    extracted_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Main classification function.

    Input:
        Output dictionary from emotion_extractor.py.

    Output:
        A structured classification for the recommendation engine.
    """

    extracted_data = validate_input(extracted_data)

    result = get_default_classification()

    # --------------------------------------------------------
    # Read extracted fields
    # --------------------------------------------------------

    intent = extracted_data.get(
        "intent",
        "general_conversation",
    )

    if intent not in USER_INTENTS:
        intent = "general_conversation"

    # Support multiple simultaneous current emotions while
    # retaining current_emotion for backward compatibility.
    current_emotions = extracted_data.get(
        "current_emotions",
        [],
    )

    if not isinstance(current_emotions, list):
        current_emotions = []

    current_emotions = [
        emotion.strip().lower()
        for emotion in current_emotions
        if isinstance(emotion, str)
        and emotion.strip().lower() in PRIMARY_EMOTIONS
    ]

    current_emotion = extracted_data.get("current_emotion")

    if current_emotion not in PRIMARY_EMOTIONS:
        current_emotion = None

    # Older extraction results may contain only current_emotion.
    if not current_emotions and current_emotion:
        current_emotions = [current_emotion]

    # Keep the singular field aligned with the primary emotion
    # in the multi-emotion list.
    if current_emotions:
        current_emotion = current_emotions[0]

    desired_emotions = extracted_data.get(
        "desired_emotions",
        [],
    )

    if not isinstance(desired_emotions, list):
        desired_emotions = []

    desired_emotions = [
        emotion.strip().lower()
        for emotion in desired_emotions
        if isinstance(emotion, str)
        and emotion.strip().lower() in PRIMARY_EMOTIONS
    ]

    desired_experiences = extracted_data.get(
        "desired_experiences",
        [],
    )

    if not isinstance(desired_experiences, list):
        desired_experiences = []

    desired_experiences = [
        experience.strip().lower()
        for experience in desired_experiences
        if isinstance(experience, str)
        and experience.strip().lower() in EMOTIONAL_EXPERIENCES
    ]

    target_emotion = extracted_data.get("target_emotion")

    if target_emotion not in PRIMARY_EMOTIONS:
        target_emotion = None

    direction = extracted_data.get("emotion_direction")

    if isinstance(direction, str):
        direction = direction.strip().upper()

    if direction not in EMOTION_DIRECTIONS:
        direction = None

    # --------------------------------------------------------
    # Check clarification requirement
    # --------------------------------------------------------

    needs_clarification = bool(
        extracted_data.get(
            "needs_clarification",
            extracted_data.get("clarification_needed", False),
        )
    )

    clarification_question = extracted_data.get(
        "clarification_question"
    )

    # --------------------------------------------------------
    # Classify request type
    # --------------------------------------------------------

    request_type = classify_request_type(
        intent=intent,
        movie_title_query=extracted_data.get(
            "movie_title_query"
        ),
        desired_emotions=desired_emotions,
        desired_experiences=desired_experiences,
        current_emotion=current_emotion,
        current_emotions=current_emotions,
    )

    # --------------------------------------------------------
    # Determine recommendation strategy
    # --------------------------------------------------------

    strategy = determine_recommendation_strategy(
        direction=direction,
        desired_emotions=desired_emotions,
        desired_experiences=desired_experiences,
        intent=intent,
    )

    # --------------------------------------------------------
    # Build final result
    # --------------------------------------------------------

    result.update({
        "request_type": request_type,
        "intent": intent,

        "current_emotion": current_emotion,
        "current_emotions": current_emotions,
        "desired_emotions": desired_emotions,
        "desired_experiences": desired_experiences,
        "target_emotion": target_emotion,

        "emotion_direction": direction,
        "recommendation_strategy": strategy,

        "needs_clarification": needs_clarification,
        "clarification_question": clarification_question,
    })

    return result


# ============================================================
# 6. HELPER: CHECK WHETHER REQUEST IS EMOTION-BASED
# ============================================================

def is_emotion_based_request(
    classification: Dict[str, Any],
) -> bool:
    """
    Check whether the request contains desired emotional
    preferences for a movie recommendation.

    A user's current emotion alone is not a movie request.
    """

    if not isinstance(classification, dict):
        return False

    return bool(
        classification.get("desired_emotions")
        or classification.get("desired_experiences")
    )


# ============================================================
# 7. HELPER: CHECK WHETHER CLARIFICATION IS REQUIRED
# ============================================================

def requires_clarification(
    classification: Dict[str, Any],
) -> bool:
    """
    Check whether the chatbot should ask the user a question.
    """

    if not isinstance(classification, dict):
        return False

    return bool(
        classification.get("needs_clarification", False)
    )


# ============================================================
# 8. HELPER: GET RECOMMENDATION STRATEGY
# ============================================================

def get_recommendation_strategy(
    classification: Dict[str, Any],
) -> str:
    """
    Return the selected recommendation strategy.
    """

    if not isinstance(classification, dict):
        return "general_recommendation"

    return classification.get(
        "recommendation_strategy",
        "general_recommendation",
    )