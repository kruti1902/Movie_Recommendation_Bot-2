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
        "wholesome",
        "feel_good",
    ],

    "playful": [
        "funny",
        "comedy",
        "humorous",
        "lighthearted",
        "playful",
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

def get_emotion_movie_tags(
    emotion: str,
) -> List[str]:
    """
    Return movie tags associated with a primary emotion.
    """

    if not emotion:
        return []

    emotion = normalize_emotion(emotion)

    if emotion not in PRIMARY_EMOTIONS:
        return []

    return EMOTION_MOVIE_TAGS.get(
        emotion,
        [],
    ).copy()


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
    Return searchable keywords for an emotional experience.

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

        "movie_tags": get_emotion_movie_tags(
            emotion
        ),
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
# 8. CLEAN STRING LIST
# ============================================================

def _clean_string_list(
    value: Any,
) -> List[str]:
    """
    Normalize a string/list input and remove duplicates safely.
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

        item = item.strip()

        if not item:
            continue

        key = item.lower()

        if key not in seen:
            cleaned.append(item)
            seen.add(key)

    return cleaned


# ============================================================
# 9. MAP USER CLASSIFICATION TO MOVIE CRITERIA
# ============================================================

def map_user_preferences(
    classification: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Convert classifier output into movie-search criteria.

    Current emotion(s) are contextual signals only.
    Desired emotions and desired experiences generate
    recommendation tags.
    """

    if not isinstance(classification, dict):
        raise ValueError(
            "Classification must be a dictionary."
        )

    # --------------------------------------------------------
    # Read current emotions
    # --------------------------------------------------------

    current_emotions = _clean_string_list(
        classification.get(
            "current_emotions",
            [],
        )
    )

    current_emotion = classification.get(
        "current_emotion"
    )

    if isinstance(current_emotion, str):
        current_emotion = current_emotion.strip() or None

    else:
        current_emotion = None

    # Backward compatibility with older extraction output.
    if not current_emotions and current_emotion:
        current_emotions = [current_emotion]

    # Preserve a primary singular value for older consumers.
    if not current_emotion and current_emotions:
        current_emotion = current_emotions[0]

    # --------------------------------------------------------
    # Read desired preferences
    # --------------------------------------------------------

    desired_emotions = _clean_string_list(
        classification.get(
            "desired_emotions",
            [],
        )
    )

    desired_experiences = _clean_string_list(
        classification.get(
            "desired_experiences",
            [],
        )
    )

    target_emotion = classification.get(
        "target_emotion"
    )

    if isinstance(target_emotion, str):
        target_emotion = target_emotion.strip() or None

    else:
        target_emotion = None

    # --------------------------------------------------------
    # Map primary current emotion
    # --------------------------------------------------------

    current_emotion_criteria = map_emotion_to_movie_criteria(
        current_emotion
    )

    # --------------------------------------------------------
    # Map all current emotions
    # --------------------------------------------------------

    current_emotions_criteria = []

    for emotion in current_emotions:

        criteria = map_emotion_to_movie_criteria(
            emotion
        )

        if criteria["emotion"]:
            current_emotions_criteria.append(
                criteria
            )

    # --------------------------------------------------------
    # Map desired emotions and target emotion
    # --------------------------------------------------------

    desired_emotion_values = list(
        desired_emotions
    )

    if (
        target_emotion
        and target_emotion.lower() not in {
            value.lower()
            for value in desired_emotion_values
        }
    ):
        desired_emotion_values.append(
            target_emotion
        )

    desired_emotion_criteria = []

    for emotion in desired_emotion_values:

        criteria = map_emotion_to_movie_criteria(
            emotion
        )

        if criteria["emotion"]:
            desired_emotion_criteria.append(
                criteria
            )

    # --------------------------------------------------------
    # Map desired experiences
    # --------------------------------------------------------

    desired_experience_criteria = []

    for experience in desired_experiences:

        criteria = map_experience_to_movie_criteria(
            experience
        )

        if criteria["experience"]:
            desired_experience_criteria.append(
                criteria
            )

    # --------------------------------------------------------
    # Collect recommendation tags
    # --------------------------------------------------------

    recommendation_tags = []

    # Only desired emotions generate recommendation tags.
    for criteria in desired_emotion_criteria:

        recommendation_tags.extend(
            criteria["movie_tags"]
        )

    # Desired experiences also generate recommendation tags.
    for criteria in desired_experience_criteria:

        recommendation_tags.extend(
            criteria["movie_tags"]
        )

    # Remove duplicate tags while preserving order.
    recommendation_tags = list(
        dict.fromkeys(recommendation_tags)
    )

    # --------------------------------------------------------
    # Return mapped preferences
    # --------------------------------------------------------

    return {
        "current_emotion": current_emotion_criteria,

        "current_emotions": current_emotions_criteria,

        "target_emotion": (
            map_emotion_to_movie_criteria(
                target_emotion
            )
            if target_emotion
            else None
        ),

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
# 10. GET ALL SUPPORTED MAPPINGS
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