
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
    Ensure that a value is returned as a list of strings.
    """

    if isinstance(value, str):
        return [value]

    if not isinstance(value, list):
        return []

    return [
        item.strip()
        for item in value
        if isinstance(item, str) and item.strip()
    ]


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
    Current emotion and desired experience are kept separate.
    This function never assumes that a user's current emotion
    is the emotion they want from a movie.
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

    current_emotion = classification.get("current_emotion")

    target_emotion = classification.get("target_emotion")

    desired_emotions = clean_list(
        classification.get("desired_emotions")
    )

    desired_experiences = clean_list(
        classification.get("desired_experiences")
    )

    needs_clarification = bool(
        classification.get("needs_clarification", False)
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
            "target_emotion": target_emotion,
            "desired_emotions": desired_emotions,
            "desired_experiences": desired_experiences,
        })

        return result

    # --------------------------------------------------------
    # Handle missing emotional direction
    # --------------------------------------------------------

    if direction not in MOOD_STRATEGIES:
        result = get_default_strategy()

        result.update({
            "current_emotion": current_emotion,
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

    return {
        "current_emotion": mood_strategy.get(
            "current_emotion"
        ),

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
