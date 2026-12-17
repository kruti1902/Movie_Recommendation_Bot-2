from typing import Any, Dict, List, Optional


# ============================================================
# 1. STRATEGY DEFINITIONS
# ============================================================

MOOD_STRATEGIES = {
    "CHANGE": {
        "name": "change_current_mood",
        "description": (
            "Recommend movies that help the user move "
            "from their current emotion toward their "
            "explicitly desired emotional experience."
        ),
        "requires_desired_experience": True,
    },

    "MATCH": {
        "name": "match_desired_emotion",
        "description": (
            "Recommend movies that match the emotion "
            "the user explicitly wants to experience."
        ),
        "requires_desired_experience": False,
    },

    "INTENSIFY": {
        "name": "intensify_current_emotion",
        "description": (
            "Recommend movies that create a stronger "
            "version of the emotional experience requested."
        ),
        "requires_desired_experience": False,
    },

    "MAINTAIN": {
        "name": "maintain_current_mood",
        "description": (
            "Recommend movies that help the user continue "
            "experiencing their current positive mood."
        ),
        "requires_desired_experience": False,
    },

    "EXPLORE": {
        "name": "explore_emotional_experience",
        "description": (
            "Recommend movies that provide the particular "
            "emotional experience the user wants to explore."
        ),
        "requires_desired_experience": True,
    },

    "ESCAPE": {
        "name": "provide_escapist_entertainment",
        "description": (
            "Recommend entertaining movies that help the "
            "user take a break from daily stress."
        ),
        "requires_desired_experience": False,
    },
}


# These requests must keep their own movie-search behavior.
# A mood strategy must not replace a title lookup, comparison,
# or ordinary genre/story-based search.
NON_EMOTIONAL_REQUEST_TYPES = {
    "movie_title_search",
    "movie_search",
    "movie_details",
    "movie_comparison",
    "genre_based_recommendation",
    "story_based_recommendation",
    "general",
}

NON_EMOTIONAL_INTENTS = {
    "movie_search",
    "movie_details",
    "movie_comparison",
    "genre_based_recommendation",
    "story_based_recommendation",
}


# ============================================================
# 2. DEFAULT STRATEGY
# ============================================================

def get_default_strategy() -> Dict[str, Any]:
    """
    Return a default strategy when no emotional direction
    has been identified.
    """

    return {
        "strategy": "general_recommendation",
        "description": (
            "Recommend movies using the user's available "
            "preferences and movie requirements."
        ),
        "current_emotion": None,
        "current_emotions": [],
        "target_emotion": None,
        "desired_emotions": [],
        "desired_experiences": [],
        "needs_clarification": False,
        "clarification_question": None,
    }


# ============================================================
# 3. CLEAN LIST VALUES
# ============================================================

def clean_list(value: Any) -> List[str]:
    """
    Ensure that a value is returned as a list of unique strings.
    Supports both a single string and a list of strings.
    """

    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        return []

    cleaned = []
    seen = set()

    for item in values:
        if not isinstance(item, str):
            continue

        item = item.strip().lower()

        if item and item not in seen:
            cleaned.append(item)
            seen.add(item)

    return cleaned


# ============================================================
# 4. GET STRATEGY DESCRIPTION
# ============================================================

def get_strategy_description(
    direction: Optional[str],
) -> str:
    """
    Return the explanation for a particular emotional direction.
    """

    if not isinstance(direction, str):
        return get_default_strategy()["description"]

    direction = direction.strip().upper()

    strategy = MOOD_STRATEGIES.get(direction)

    if not strategy:
        return get_default_strategy()["description"]

    return strategy["description"]


# ============================================================
# 5. BUILD MOOD STRATEGY
# ============================================================

def build_mood_strategy(
    classification: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build the recommendation strategy from classifier output.

    Important:
    - Current emotion(s) and desired experience are kept separate.
    - Multiple current emotions are supported.
    - Current emotions are never treated as desired movie emotions.
    - Explicit title, details, comparison, genre and story requests
      are not overridden by an emotional strategy.
    """

    if not isinstance(classification, dict):
        raise ValueError(
            "Classification must be a dictionary."
        )

    # --------------------------------------------------------
    # Read classification fields
    # --------------------------------------------------------

    direction = classification.get("emotion_direction")

    if isinstance(direction, str):
        direction = direction.strip().upper()
    else:
        direction = None

    current_emotions = clean_list(
        classification.get("current_emotions")
    )

    # Backward compatibility with older extraction/classifier output.
    current_emotion = classification.get("current_emotion")

    if isinstance(current_emotion, str):
        current_emotion = current_emotion.strip().lower() or None
    else:
        current_emotion = None

    if not current_emotions and current_emotion:
        current_emotions = [current_emotion]

    # Keep the singular field populated for existing downstream code.
    if not current_emotion and current_emotions:
        current_emotion = current_emotions[0]

    target_emotion = classification.get("target_emotion")

    if isinstance(target_emotion, str):
        target_emotion = target_emotion.strip().lower() or None
    else:
        target_emotion = None

    desired_emotions = clean_list(
        classification.get("desired_emotions")
    )

    desired_experiences = clean_list(
        classification.get("desired_experiences")
    )

    request_type = str(
        classification.get("request_type") or ""
    ).strip().lower()

    intent = str(
        classification.get("intent") or ""
    ).strip().lower()

    # --------------------------------------------------------
    # Preserve explicit non-emotional movie requests
    # --------------------------------------------------------

    has_emotional_targets = bool(
        current_emotions
        or current_emotion
        or desired_emotions
        or desired_experiences
        or target_emotion
    )

    explicit_lookup_request = (
        request_type in {
            "movie_title_search",
            "movie_search",
            "movie_details",
            "movie_comparison",
        }
        or intent in {
            "movie_search",
            "movie_details",
            "movie_comparison",
        }
    )

    non_emotional_browse_request = (
        request_type in {
            "genre_based_recommendation",
            "story_based_recommendation",
            "general",
        }
        or intent in {
            "genre_based_recommendation",
            "story_based_recommendation",
        }
    )

    if (
        explicit_lookup_request
        or (
            non_emotional_browse_request
            and not has_emotional_targets
        )
    ):
        result = get_default_strategy()

        result.update({
            "current_emotion": current_emotion,
            "current_emotions": current_emotions,
            "target_emotion": target_emotion,
            "desired_emotions": desired_emotions,
            "desired_experiences": desired_experiences,
        })

        return result

    needs_clarification = bool(
        classification.get(
            "needs_clarification",
            classification.get("clarification_needed", False),
        )
    )

    clarification_question = classification.get(
        "clarification_question"
    )

    # --------------------------------------------------------
    # Handle clarification
    # --------------------------------------------------------

    if needs_clarification:
        result = get_default_strategy()

        result.update({
            "needs_clarification": True,
            "clarification_question": clarification_question,
            "current_emotion": current_emotion,
            "current_emotions": current_emotions,
            "target_emotion": target_emotion,
            "desired_emotions": desired_emotions,
            "desired_experiences": desired_experiences,
        })

        return result

    # --------------------------------------------------------
    # Infer a safe strategy when direction is missing
    # --------------------------------------------------------

    if direction not in MOOD_STRATEGIES:
        if desired_emotions:
            direction = "MATCH"
        elif desired_experiences:
            direction = "EXPLORE"
        else:
            result = get_default_strategy()

            result.update({
                "current_emotion": current_emotion,
                "current_emotions": current_emotions,
                "target_emotion": target_emotion,
                "desired_emotions": desired_emotions,
                "desired_experiences": desired_experiences,
            })

            return result

    strategy_data = MOOD_STRATEGIES[direction]

    # --------------------------------------------------------
    # Check whether required preferences are available
    # --------------------------------------------------------

    if (
        strategy_data["requires_desired_experience"]
        and not desired_experiences
        and not desired_emotions
        and not target_emotion
    ):
        return {
            "strategy": strategy_data["name"],
            "description": strategy_data["description"],
            "current_emotion": current_emotion,
            "current_emotions": current_emotions,
            "target_emotion": target_emotion,
            "desired_emotions": desired_emotions,
            "desired_experiences": desired_experiences,
            "needs_clarification": True,
            "clarification_question": (
                "What kind of emotional experience would "
                "you like the movie to give you?"
            ),
        }

    # --------------------------------------------------------
    # Build final strategy
    # --------------------------------------------------------

    result = {
        "strategy": strategy_data["name"],
        "description": strategy_data["description"],

        "current_emotion": current_emotion,
        "current_emotions": current_emotions,
        "target_emotion": target_emotion,

        "desired_emotions": desired_emotions,
        "desired_experiences": desired_experiences,

        "needs_clarification": False,
        "clarification_question": None,
    }

    return result


# ============================================================
# 6. GET MOVIE EXPERIENCE TARGETS
# ============================================================

def get_movie_experience_targets(
    mood_strategy: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Return the emotional targets that the movie retrieval
    and ranking services should use.
    """

    if not isinstance(mood_strategy, dict):
        raise ValueError(
            "Mood strategy must be a dictionary."
        )

    current_emotions = clean_list(
        mood_strategy.get("current_emotions")
    )

    current_emotion = mood_strategy.get("current_emotion")

    if isinstance(current_emotion, str):
        current_emotion = current_emotion.strip().lower() or None
    else:
        current_emotion = None

    if not current_emotions and current_emotion:
        current_emotions = [current_emotion]

    if not current_emotion and current_emotions:
        current_emotion = current_emotions[0]

    return {
        "current_emotion": current_emotion,

        "current_emotions": current_emotions,

        "target_emotion": mood_strategy.get(
            "target_emotion"
        ),

        "desired_emotions": clean_list(
            mood_strategy.get("desired_emotions")
        ),

        "desired_experiences": clean_list(
            mood_strategy.get("desired_experiences")
        ),

        "strategy": mood_strategy.get(
            "strategy",
            "general_recommendation",
        ),
    }


# ============================================================
# 7. CHECK WHETHER STRATEGY NEEDS CLARIFICATION
# ============================================================

def strategy_needs_clarification(
    mood_strategy: Dict[str, Any],
) -> bool:
    """
    Check whether more information is required from the user.
    """

    if not isinstance(mood_strategy, dict):
        return False

    return bool(
        mood_strategy.get("needs_clarification", False)
    )