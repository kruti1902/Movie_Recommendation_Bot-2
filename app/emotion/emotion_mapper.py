
from typing import Any, Dict, List

from app.emotion.emotion_taxonomy import (
    PRIMARY_EMOTIONS,
    EMOTIONAL_EXPERIENCES,
    EXPERIENCE_KEYWORDS,
    normalize_emotion,
)


# ============================================================
# 1. EMOTION TO MOVIE TAG MAPPING
# ============================================================

EMOTION_MOVIE_TAGS = {
    "happiness": [
        "feel_good",
        "comedy",
        "uplifting",
        "wholesome",
        "cheerful",
        "lighthearted",
    ],

    "sadness": [
        "emotional",
        "melancholic",
        "tearjerker",
        "tragic",
        "bittersweet",
    ],

    "heartbreak": [
        "heartbreaking_romance",
        "separation",
        "lost_love",
        "moving_on",
        "healing",
    ],

    "loneliness": [
        "belonging",
        "connection",
        "friendship",
        "comforting",
        "emotional",
    ],

    "love": [
        "romance",
        "cute_romance",
        "intense_romance",
        "heartbreaking_romance",
        "slow_burn",
    ],

    "anger": [
        "revenge_driven",
        "justice",
        "rebellion",
        "empowerment",
        "action",
    ],

    "fear": [
        "psychological_thriller",
        "horror",
        "suspense",
        "survival",
        "mystery",
    ],

    "excitement": [
        "adventure",
        "thriller",
        "action",
        "mind_bending",
        "fast_paced",
    ],

    "motivation": [
        "motivational",
        "inspirational",
        "personal_growth",
        "ambition",
        "overcoming_failure",
    ],

    "nostalgia": [
        "nostalgic",
        "childhood",
        "school_life",
        "friendship",
        "coming_of_age",
    ],

    "peace": [
        "comforting",
        "healing",
        "hopeful",
        "calming",
        "slow_living",
    ],
}


# ============================================================
# 2. EXPERIENCE TO MOVIE TAG MAPPING
# ============================================================

EXPERIENCE_MOVIE_TAGS = {
    "feel_good": [
        "uplifting",
        "positive",
        "cheerful",
        "funny",
        "wholesome",
        "feel_good",
    ],

    "cute_romance": [
        "cute_couple",
        "innocent_love",
        "sweet_romance",
        "adorable_relationship",
        "light_romance",
    ],

    "intense_romance": [
        "passionate_love",
        "deep_relationship",
        "intense_love_story",
        "emotional_connection",
    ],

    "heartbreaking_romance": [
        "separation",
        "lost_love",
        "unrequited_love",
        "tragic_romance",
        "betrayal",
    ],

    "bittersweet": [
        "bittersweet",
        "nostalgic",
        "emotional",
        "love_and_loss",
    ],

    "tearjerker": [
        "emotional",
        "heartbreaking",
        "tragic",
        "grief",
        "loss",
    ],

    "comforting": [
        "warm",
        "comforting",
        "hopeful",
        "friendship",
        "family",
    ],

    "healing": [
        "acceptance",
        "recovery",
        "moving_forward",
        "self_discovery",
        "personal_growth",
    ],

    "escapist": [
        "entertaining",
        "adventure",
        "comedy",
        "fantasy",
        "fast_paced",
    ],

    "motivational": [
        "determination",
        "ambition",
        "success",
        "overcoming_failure",
        "inspiration",
    ],

    "nostalgic": [
        "childhood",
        "school",
        "friendship",
        "memories",
        "coming_of_age",
    ],

    "revenge_driven": [
        "revenge",
        "justice",
        "betrayal",
        "retaliation",
    ],

    "psychological_thriller": [
        "suspense",
        "psychological_tension",
        "mystery",
        "paranoia",
        "mind_games",
    ],

    "mind_bending": [
        "complex_story",
        "unexpected_twist",
        "psychological",
        "reality",
        "perception",
    ],

    "dark_comedy": [
        "dark_humor",
        "satire",
        "irony",
        "dark_situations",
    ],

    "adventure": [
        "exploration",
        "discovery",
        "adventure",
        "excitement",
        "journey",
    ],

    "inspirational": [
        "courage",
        "overcoming_obstacles",
        "achievement",
        "determination",
    ],
}


# ============================================================
# 3. GET TAGS FOR A PRIMARY EMOTION
# ============================================================

def get_emotion_movie_tags(emotion: str) -> List[str]:
    """
    Return movie tags associated with a primary emotion.
    """

    if not emotion:
        return []

    emotion = normalize_emotion(emotion)

    if emotion not in PRIMARY_EMOTIONS:
        return []

    return EMOTION_MOVIE_TAGS.get(emotion, []).copy()


# ============================================================
# 4. GET TAGS FOR AN EMOTIONAL EXPERIENCE
# ============================================================

def get_experience_movie_tags(
    experience: str,
) -> List[str]:
    """
    Return movie tags associated with an emotional experience.
    """

    if not experience:
        return []

    experience = experience.strip().lower().replace(
        " ",
        "_",
    )

    if experience not in EMOTIONAL_EXPERIENCES:
        return []

    return EXPERIENCE_MOVIE_TAGS.get(
        experience,
        [],
    ).copy()


# ============================================================
# 5. GET EXPERIENCE KEYWORDS
# ============================================================

def get_experience_search_keywords(
    experience: str,
) -> List[str]:
    """
    Return searchable keywords for a movie experience.

    Uses the original taxonomy keyword mapping.
    """

    if not experience:
        return []

    experience = experience.strip().lower().replace(
        " ",
        "_",
    )

    return EXPERIENCE_KEYWORDS.get(
        experience,
        [],
    ).copy()


# ============================================================
# 6. MAP EMOTION TO COMPLETE MOVIE CRITERIA
# ============================================================

def map_emotion_to_movie_criteria(
    emotion: str,
) -> Dict[str, Any]:
    """
    Convert an emotion into movie recommendation criteria.
    """

    if not emotion:
        return {
            "emotion": None,
            "emotional_subcategories": [],
            "movie_tags": [],
        }

    emotion = normalize_emotion(emotion)

    if emotion not in PRIMARY_EMOTIONS:
        return {
            "emotion": None,
            "emotional_subcategories": [],
            "movie_tags": [],
        }

    return {
        "emotion": emotion,
        "emotional_subcategories": PRIMARY_EMOTIONS[
            emotion
        ]["subcategories"].copy(),

        "movie_tags": get_emotion_movie_tags(emotion),
    }


# ============================================================
# 7. MAP EXPERIENCE TO COMPLETE MOVIE CRITERIA
# ============================================================

def map_experience_to_movie_criteria(
    experience: str,
) -> Dict[str, Any]:
    """
    Convert an emotional experience into movie criteria.
    """

    if not experience:
        return {
            "experience": None,
            "related_emotions": [],
            "movie_tags": [],
            "search_keywords": [],
        }

    experience = experience.strip().lower().replace(
        " ",
        "_",
    )

    experience_data = EMOTIONAL_EXPERIENCES.get(
        experience
    )

    if not experience_data:
        return {
            "experience": None,
            "related_emotions": [],
            "movie_tags": [],
            "search_keywords": [],
        }

    return {
        "experience": experience,

        "related_emotions": experience_data[
            "emotions"
        ].copy(),

        "movie_tags": get_experience_movie_tags(
            experience
        ),

        "search_keywords": get_experience_search_keywords(
            experience
        ),
    }


# ============================================================
# 8. MAP USER CLASSIFICATION TO MOVIE CRITERIA
# ============================================================

def map_user_preferences(
    classification: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Convert the classifier output into movie-search criteria.

    Current emotion and desired experience are kept separate.
    The desired experience receives recommendation priority.
    """

    if not isinstance(classification, dict):
        raise ValueError(
            "Classification must be a dictionary."
        )

    current_emotion = classification.get(
        "current_emotion"
    )

    desired_emotions = classification.get(
        "desired_emotions",
        [],
    )

    desired_experiences = classification.get(
        "desired_experiences",
        [],
    )

    if not isinstance(desired_emotions, list):
        desired_emotions = []

    if not isinstance(desired_experiences, list):
        desired_experiences = []

    # --------------------------------------------------------
    # Map current emotion
    # --------------------------------------------------------

    current_emotion_criteria = map_emotion_to_movie_criteria(
        current_emotion
    )

    # --------------------------------------------------------
    # Map desired emotions
    # --------------------------------------------------------

    desired_emotion_criteria = []

    for emotion in desired_emotions:
        criteria = map_emotion_to_movie_criteria(
            emotion
        )

        if criteria["emotion"]:
            desired_emotion_criteria.append(criteria)

    # --------------------------------------------------------
    # Map desired experiences
    # --------------------------------------------------------

    desired_experience_criteria = []

    for experience in desired_experiences:
        criteria = map_experience_to_movie_criteria(
            experience
        )

        if criteria["experience"]:
            desired_experience_criteria.append(criteria)

    # --------------------------------------------------------
    # Collect recommendation tags
    # --------------------------------------------------------

    recommendation_tags = []

    for criteria in desired_emotion_criteria:
        recommendation_tags.extend(
            criteria["movie_tags"]
        )

    for criteria in desired_experience_criteria:
        recommendation_tags.extend(
            criteria["movie_tags"]
        )

    # Remove duplicate tags while preserving order.
    recommendation_tags = list(
        dict.fromkeys(recommendation_tags)
    )

    return {
        "current_emotion": current_emotion_criteria,

        "desired_emotions": desired_emotion_criteria,

        "desired_experiences": desired_experience_criteria,

        "recommendation_tags": recommendation_tags,

        "emotion_direction": classification.get(
            "emotion_direction"
        ),

        "recommendation_strategy": classification.get(
            "recommendation_strategy"
        ),
    }


# ============================================================
# 9. GET ALL SUPPORTED MAPPINGS
# ============================================================

def get_all_emotion_mappings() -> Dict[str, Any]:
    """
    Return all available emotion and experience mappings.
    Useful for debugging and evaluation.
    """

    return {
        "emotions": EMOTION_MOVIE_TAGS.copy(),
        "experiences": EXPERIENCE_MOVIE_TAGS.copy(),
    }
