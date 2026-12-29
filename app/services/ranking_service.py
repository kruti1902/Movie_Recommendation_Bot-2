
"""
FeelFlix - Ranking Service

Ranks movies using emotional relevance, desired experiences,
semantic similarity, genres, ending preferences, ratings,
vote confidence, and popularity.

Desired emotional experiences receive priority over the
user's current emotional state.
"""

import logging
import re
from math import isfinite, log1p


logger = logging.getLogger(__name__)


# =====================================================
# 1. CONFIGURATION
# =====================================================

DEFAULT_TOP_K = 10

WEIGHTS = {
    "experience": 0.27,
    "emotion": 0.23,
    "similarity": 0.16,
    "genre": 0.10,
    "ending": 0.05,
    "intensity": 0.04,
    "rating": 0.10,
    "popularity": 0.05,
    "story": 0.15,
}

# Bayesian rating defaults.
# Low-vote movies are pulled towards the database-wide average.
RATING_PRIOR = 6.0
RATING_PRIOR_VOTES = 50


# =====================================================
# 2. HELPERS
# =====================================================

def normalize_text(value):
    """Normalize text consistently."""

    if value is None:
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def normalize_list(value):
    """Convert strings and collections into normalized lists."""

    if value is None:
        return []

    if isinstance(value, str):
        value = value.replace("|", ",").replace(";", ",")

        return list(dict.fromkeys(
            normalize_text(item)
            for item in value.split(",")
            if normalize_text(item)
        ))

    if isinstance(value, dict):
        # Support TMDB genre objects and JSON dictionaries.
        if "name" in value:
            return normalize_list(value["name"])

        normalized = []

        for item in value.values():
            if item is not None:
                normalized.extend(normalize_list(item))

        return list(dict.fromkeys(normalized))

    if isinstance(value, (list, tuple, set)):
        normalized = []

        for item in value:
            if item is not None:
                normalized.extend(normalize_list(item))

        return list(dict.fromkeys(normalized))

    return []


def safe_number(value, default=0.0):
    """Convert a value into a safe finite number."""

    try:
        number = float(value)

        if not isfinite(number):
            return default

        return number

    except (TypeError, ValueError):
        return default


def get_movie_list(movie, field):
    """Safely retrieve and normalize a movie list field."""

    return normalize_list(getattr(movie, field, None))


def get_first_movie_value(movie, *fields):
    """Return the first available non-None movie attribute."""

    for field in fields:
        value = getattr(movie, field, None)

        if value is not None:
            return value

    return None


def get_preferences(parsed_query):
    """Extract user preferences safely."""

    if not isinstance(parsed_query, dict):
        return {}

    return parsed_query


def get_emotion_direction(preferences):
    """Return a normalized emotion direction."""

    direction = preferences.get("emotion_direction", "MATCH")

    if not isinstance(direction, str):
        return "MATCH"

    direction = direction.strip().upper()

    valid_directions = {
        "MATCH",
        "CHANGE",
        "INTENSIFY",
        "MAINTAIN",
        "EXPLORE",
        "ESCAPE",
    }

    return direction if direction in valid_directions else "MATCH"


def get_desired_experiences(preferences):
    """Get desired experiences with backward compatibility."""

    desired = normalize_list(
        preferences.get("desired_experiences")
    )

    if not desired:
        desired = normalize_list(
            preferences.get("desired_experience")
        )

    return desired


def get_desired_emotions(preferences):
    """Get desired emotions with backward compatibility."""

    desired = normalize_list(
        preferences.get("desired_emotions")
    )

    desired.extend(
        normalize_list(preferences.get("target_emotion"))
    )

    return list(dict.fromkeys(desired))


def get_current_emotions(preferences):
    """Get current emotions with backward compatibility."""

    current = normalize_list(
        preferences.get("current_emotions")
    )

    if not current:
        current = normalize_list(
            preferences.get("current_emotion")
        )

    return current


# =====================================================
# 3. EXPERIENCE MATCHING
# =====================================================

EXPERIENCE_ALIASES = {
    "playful": {
        "playful", "funny", "humorous", "fun", "comedy"
    },
    "feel_good": {
        "feel_good", "uplifting", "wholesome", "positive"
    },
    "comforting": {
        "comforting", "comfort", "soothing", "healing"
    },
    "healing": {
        "healing", "comforting", "peaceful"
    },
    "peaceful": {
        "peaceful", "calming", "relaxing"
    },
    "calming": {
        "calming", "peaceful", "relaxing"
    },
    "heartbreaking": {
        "heartbreaking", "heart_break", "tragic"
    },
    "romantic": {
        "romantic", "romance", "love_story"
    },
    "motivational": {
        "motivational", "inspiring", "inspirational"
    },
}


SEVERE_NEGATIVE_TERMS = {
    "rape",
    "pedophilia",
    "pedophile",
    "sexual assault",
    "child abuse",
    "stalker",
    "stalking",
    "sexual violence",
    "domestic abuse",
    "torture",
}

STRONG_CONFLICT_EXPERIENCES = {
    "revenge_driven",
    "tragic",
    "heartbreaking",
    "tearjerker",
    "dark",
    "disturbing",
    "bleak",
}



def is_positive_mood_change_request(preferences):
    """Identify positive experiences in CHANGE and EXPLORE requests."""

    if get_emotion_direction(preferences) not in {
        "CHANGE",
        "EXPLORE",
    }:
        return False

    positive_experiences = {
        "feel_good",
        "comforting",
        "healing",
        "peaceful",
        "calming",
    }

    positive_terms = set(positive_experiences)

    for experience in positive_experiences:
        positive_terms.update(
            EXPERIENCE_ALIASES.get(experience, {experience})
        )

    desired = set(get_desired_experiences(preferences))

    return bool(desired.intersection(positive_terms))


def has_severe_negative_content(movie):
    """Detect explicit severe themes in available movie metadata."""

    fields = [
        get_first_movie_value(movie, "keywords"),
        get_first_movie_value(movie, "overview"),
        get_first_movie_value(movie, "storyline"),
        get_first_movie_value(movie, "themes"),
    ]

    text_parts = []

    for value in fields:
        if isinstance(value, dict):
            value = list(value.values())

        if isinstance(value, (list, tuple, set)):
            text_parts.extend(
                str(item) for item in value if item is not None
            )
        elif value is not None:
            text_parts.append(str(value))

    text = re.sub(r"[_-]+", " ", " ".join(text_parts).lower())

    for term in SEVERE_NEGATIVE_TERMS:
        normalized_term = re.sub(r"[_-]+", " ", term.lower())
        pattern = r"(?<!\w)" + re.escape(normalized_term) + r"(?!\w)"

        if re.search(pattern, text):
            return True

    return False
def calculate_experience_score(movie, preferences):
    """Score desired experiences and penalize explicit conflicts."""

    desired = get_desired_experiences(preferences)

    if not desired:
        return 0.5

    actual = set(get_movie_list(movie, "emotional_experiences"))

    if not actual:
        score = 0.5
    else:
        matches = 0

        for experience in desired:
            accepted = EXPERIENCE_ALIASES.get(
                experience, {experience}
            )
            if accepted.intersection(actual):
                matches += 1

        score = matches / len(desired)

    if (
        is_positive_mood_change_request(preferences)
        and "bittersweet" in actual
    ):
        is_feel_good_explore = (
            get_emotion_direction(preferences) == "EXPLORE"
            and "feel_good" in desired
        )

        score -= 0.20 if is_feel_good_explore else 0.10

    return max(0.0, min(score, 1.0))


# =====================================================
# 4. EMOTION SCORE
# =====================================================

EMOTION_ALIASES = {
    "happy": {"happy", "happiness", "joy", "joyful"},
    "happiness": {"happiness", "happy", "joy", "joyful"},
    "sad": {"sad", "sadness", "sorrow"},
    "sadness": {"sadness", "sad", "sorrow"},
    "love": {"love", "romance", "romantic"},
    "romance": {"romance", "love", "romantic"},
    "peace": {"peace", "peaceful", "calm"},
    "peaceful": {"peaceful", "peace", "calm"},
    "fear": {"fear", "fearful", "scared"},
    "excitement": {"excitement", "excited", "thrilling"},
}


def calculate_emotion_score(movie, preferences):
    """
    Score emotional relevance.

    Desired emotions receive priority over current emotions.
    """

    desired_emotions = get_desired_emotions(preferences)
    current_emotions = get_current_emotions(preferences)

    if not desired_emotions and not current_emotions:
        return 0.5

    actual_emotions = set(
        get_movie_list(movie, "primary_emotions")
        + get_movie_list(movie, "secondary_emotions")
    )

    if not actual_emotions:
        return 0.5

    def calculate_match_score(requested):
        if not requested:
            return 0.5

        matches = 0

        for emotion in requested:
            accepted = EMOTION_ALIASES.get(
                emotion,
                {emotion},
            )

            if accepted.intersection(actual_emotions):
                matches += 1

        return matches / len(requested)

    desired_score = calculate_match_score(desired_emotions)
    current_score = calculate_match_score(current_emotions)

    direction = get_emotion_direction(preferences)

    if direction in {"CHANGE", "ESCAPE"}:

        if current_emotions:
            return (
                desired_score * 0.90
                + (1.0 - current_score) * 0.10
            )

        return desired_score

    if direction == "INTENSIFY":

        if desired_emotions and current_emotions:
            return (
                desired_score * 0.50
                + current_score * 0.50
            )

        return (
            desired_score
            if desired_emotions
            else current_score
        )

    if direction == "MAINTAIN":

        if desired_emotions and current_emotions:
            return (
                desired_score * 0.75
                + current_score * 0.25
            )

        return (
            desired_score
            if desired_emotions
            else current_score
        )

    if direction == "EXPLORE":

        if desired_emotions and current_emotions:
            return (
                desired_score * 0.85
                + current_score * 0.15
            )

        return (
            desired_score
            if desired_emotions
            else current_score
        )

    if desired_emotions and current_emotions:
        return (
            desired_score * 0.75
            + current_score * 0.25
        )

    return (
        desired_score
        if desired_emotions
        else current_score
    )


# =====================================================
# 5. SIMILARITY SCORE
# =====================================================
def calculate_similarity_score(movie):
    """
    Prefer the hybrid ML score.
    Fall back to pgvector cosine similarity when unavailable.
    """

    hybrid_score = getattr(movie, "hybrid_score", None)

    if hybrid_score is not None:
        hybrid_score = safe_number(
            hybrid_score,
            default=None,
        )

        if hybrid_score is not None:
            return max(0.0, min(1.0, hybrid_score))

    distance = getattr(
        movie,
        "similarity_distance",
        None,
    )

    if distance is None:
        return 0.5

    distance = safe_number(distance, default=1.0)

    return max(0.0, min(1.0, 1.0 - distance))


# =====================================================
# 6. GENRE SCORE
# =====================================================

GENRE_ALIASES = {
    "sci_fi": {"sci_fi", "science_fiction"},
    "science_fiction": {"sci_fi", "science_fiction"},
    "rom_com": {"rom_com", "romantic_comedy"},
    "romantic_comedy": {"rom_com", "romantic_comedy"},
}


def calculate_genre_score(movie, preferences):
    desired = normalize_list(preferences.get("genres"))

    if not desired:
        return 0.5

    actual = set(get_movie_list(movie, "genres"))

    if not actual:
        return 0.5

    matched_desired = set()
    matched_actual = set()

    for genre in desired:
        accepted = GENRE_ALIASES.get(genre, {genre})
        matches = accepted.intersection(actual)

        if matches:
            matched_desired.add(genre)
            matched_actual.update(matches)

    recall = len(matched_desired) / len(desired)
    precision = len(matched_actual) / len(actual)

    return round(
        (0.70 * recall) + (0.30 * precision),
        4,
    )


def calculate_intensity_score(movie, preferences):
    """Compare requested intensity with movie intensity."""

    requested = preferences.get("intensity")

    if requested is None:
        return 0.5

    requested = safe_number(requested, default=-1)

    if not 1 <= requested <= 5:
        return 0.5

    actual = safe_number(
        get_first_movie_value(
            movie,
            "intensity",
            "emotional_intensity",
        ),
        default=-1,
    )

    if not 1 <= actual <= 5:
        return 0.5

    return max(
        0.0,
        1.0 - (abs(requested - actual) / 4.0),
    )


# =====================================================
# 8. RATING SCORE
# =====================================================

def calculate_rating_score(movie):
    """
    Calculate a Bayesian-adjusted rating.

    Movies with very few votes are pulled towards a prior rating
    so that one-vote 10/10 movies do not dominate recommendations.
    """

    rating = safe_number(
        getattr(movie, "rating", None),
        default=-1,
    )

    if not 0 <= rating <= 10:
        return 0.5

    vote_count = safe_number(
        get_first_movie_value(
            movie,
            "vote_count",
            "votes",
        ),
        default=0,
    )

    vote_count = max(0, vote_count)

    adjusted_rating = (
        (vote_count / (vote_count + RATING_PRIOR_VOTES))
        * rating
        + (
            RATING_PRIOR_VOTES
            / (vote_count + RATING_PRIOR_VOTES)
        )
        * RATING_PRIOR
    )

    return max(
        0.0,
        min(adjusted_rating / 10.0, 1.0),
    )


# =====================================================
# 9. POPULARITY SCORE
# =====================================================

def calculate_popularity_score(movie):
    """
    Calculate normalized popularity using available metadata.

    Popularity and vote count are combined when available.
    """

    popularity = safe_number(
        getattr(movie, "popularity", None),
        default=0,
    )

    vote_count = safe_number(
        get_first_movie_value(
            movie,
            "vote_count",
            "votes",
        ),
        default=0,
    )

    popularity_score = (
        min(log1p(max(popularity, 0)) / 10.0, 1.0)
        if popularity > 0
        else 0.0
    )

    vote_score = (
        min(log1p(max(vote_count, 0)) / 10.0, 1.0)
        if vote_count > 0
        else 0.0
    )

    if popularity > 0 and vote_count > 0:
        return (
            popularity_score * 0.50
            + vote_score * 0.50
        )

    if popularity > 0:
        return popularity_score

    return vote_score


# =====================================================
# 10. ENDING SCORE
# =====================================================

def calculate_ending_score(movie, preferences):
    """Check whether the ending matches user preference."""

    desired = preferences.get("ending_preference")

    if not desired or normalize_text(desired) == "any":
        return 0.5

    desired = normalize_text(desired)

    actual = normalize_text(
        getattr(movie, "ending_type", None)
    )

    aliases = {
        "happy": {"happy", "happy_ending", "hopeful"},
        "sad": {"sad", "sad_ending", "tragic"},
        "tragic": {"sad", "sad_ending", "tragic"},
        "bittersweet": {"bittersweet", "mixed"},
        "open": {"open", "open_ending"},
        "hopeful": {"hopeful", "hopeful_ending", "positive"},
    }

    accepted = aliases.get(desired, {desired})

    if actual and actual != "unknown":
        return 1.0 if actual in accepted else 0.0

    is_happy_ending = getattr(
        movie,
        "is_happy_ending",
        None,
    )

    if is_happy_ending is not None:

        if desired in {"happy", "positive", "hopeful"}:
            return 1.0 if is_happy_ending else 0.0

        if desired in {"sad", "tragic", "unhappy"}:
            return 0.0 if is_happy_ending else 1.0

    return 0.5



# =====================================================
# 10. STORY PREFERENCE SCORING
# =====================================================

STORY_PREFERENCE_SIGNALS = {
    "light_hearted": {
        "positive": {
            "feel_good", "playful", "wholesome", "uplifting",
            "lighthearted", "cheerful", "funny", "humorous",
            "joyful", "optimistic", "comedy",
        },
        "negative": {
            "dark_comedy", "tragic", "horror", "disturbing",
            "heartbreaking", "grief", "bleak", "depressing",
            "violent", "revenge_driven",
        },
    },
    "lighthearted": {
        "positive": {
            "feel_good", "playful", "wholesome", "uplifting",
            "lighthearted", "cheerful", "funny", "humorous",
            "joyful", "optimistic", "comedy",
        },
        "negative": {
            "dark_comedy", "tragic", "horror", "disturbing",
            "heartbreaking", "grief", "bleak", "depressing",
            "violent", "revenge_driven",
        },
    },
    "funny": {
        "positive": {
            "funny", "humorous", "comedy", "playful",
            "witty", "comic", "lighthearted",
        },
        "negative": set(),
    },
    "playful": {
        "positive": {
            "playful", "funny", "humorous", "lighthearted",
            "feel_good", "cheerful", "comedy",
        },
        "negative": {
            "dark_comedy", "tragic", "horror", "disturbing",
            "bleak", "depressing",
        },
    },
    "dark_comedy": {
        "positive": {"dark_comedy", "black_comedy", "dark_humor"},
        "negative": set(),
    },
    "romantic": {
        "positive": {"romantic", "romance", "love", "cute_romance"},
        "negative": set(),
    },
    "motivational": {
        "positive": {"motivational", "inspirational", "inspiring", "hope"},
        "negative": set(),
    },
    "intense": {
        "positive": {"emotionally_intense", "intense", "powerful"},
        "negative": set(),
    },
}


def calculate_story_preference_score(movie, preferences):
    """Score how closely a movie matches requested story preferences."""

    requested = normalize_list(
        preferences.get("story_preferences")
    )

    if not requested:
        return 0.5

    def read_field(field):
        if isinstance(movie, dict):
            return movie.get(field)
        return getattr(movie, field, None)

    def collect_tags(value):
        tags = set()

        if isinstance(value, dict):
            for key, item in value.items():
                tags.update(normalize_list(key))
                tags.update(collect_tags(item))
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                tags.update(collect_tags(item))
        elif isinstance(value, str):
            tags.update(normalize_list(value))

        return tags

    metadata = set()

    for field in (
        "emotional_experiences",
        "mood_tags",
        "themes",
        "keywords",
    ):
        metadata.update(collect_tags(read_field(field)))

    story_text = " ".join(
        str(read_field(field) or "").lower().replace("-", " ")
        for field in (
            "overview",
            "storyline",
            "tagline",
            "emotional_tone",
        )
    )

    scores = []

    for preference in requested:
        signals = STORY_PREFERENCE_SIGNALS.get(preference)

        if signals is None:
            scores.append(0.5)
            continue

        positive = signals["positive"]
        negative = signals["negative"]

        positive_match = bool(metadata.intersection(positive))
        negative_match = bool(metadata.intersection(negative))

        if not positive_match:
            positive_match = any(
                term.replace("_", " ") in story_text
                for term in positive
            )

        if not negative_match:
            negative_match = any(
                term.replace("_", " ") in story_text
                for term in negative
            )

        if positive_match and negative_match:
            scores.append(0.55)
        elif positive_match:
            scores.append(1.0)
        elif negative_match:
            scores.append(0.10)
        else:
            scores.append(0.5)

    return sum(scores) / len(scores)


# =====================================================
# 11. FINAL MOVIE SCORE
# =====================================================

def calculate_movie_score(movie, parsed_query=None):
    """Calculate the final weighted recommendation score."""

    preferences = get_preferences(parsed_query)

    scores = {
        "experience": calculate_experience_score(
            movie, preferences
        ),
        "emotion": calculate_emotion_score(
            movie, preferences
        ),
        "similarity": calculate_similarity_score(movie),
        "genre": calculate_genre_score(
            movie, preferences
        ),
        "ending": calculate_ending_score(
            movie, preferences
        ),
        "intensity": calculate_intensity_score(
            movie, preferences
        ),
        "rating": calculate_rating_score(movie),
        "popularity": calculate_popularity_score(movie),
        "story": calculate_story_preference_score(
            movie, preferences
        ),
    }

    active_weights = dict(WEIGHTS)

    # Only activate requested preference components.
    if not get_desired_experiences(preferences):
        active_weights.pop("experience", None)

    if not (
        get_desired_emotions(preferences)
        or get_current_emotions(preferences)
    ):
        active_weights.pop("emotion", None)

    if not normalize_list(preferences.get("genres")):
        active_weights.pop("genre", None)

    ending_preference = preferences.get(
        "ending_preference",
        "any",
    )

    if (
        not ending_preference
        or normalize_text(ending_preference) == "any"
    ):
        active_weights.pop("ending", None)

    if preferences.get("intensity") is None:
        active_weights.pop("intensity", None)

    if not normalize_list(preferences.get("story_preferences")):
        active_weights.pop("story", None)

    # For explicit mood-change requests, missing emotional evidence
    # must not cause the emotional weights to be redistributed.
    # Give missing evidence a conservative score instead.
    is_mood_change = is_positive_mood_change_request(
        preferences
    )

    has_experience_tags = bool(
        get_movie_list(movie, "emotional_experiences")
    )

    has_emotion_tags = bool(
        get_movie_list(movie, "primary_emotions")
        or get_movie_list(movie, "secondary_emotions")
    )

    if not has_experience_tags:
        if (
            is_mood_change
            and get_desired_experiences(preferences)
        ):
            scores["experience"] = 0.20
        else:
            active_weights.pop("experience", None)

    if not has_emotion_tags:
        if is_mood_change and get_desired_emotions(preferences):
            scores["emotion"] = 0.20
        else:
            active_weights.pop("emotion", None)

    total_weight = sum(active_weights.values())

    if total_weight <= 0:
        final_score = 0.0

    else:
        final_score = sum(
            scores[key] * weight
            for key, weight in active_weights.items()
        ) / total_weight

    # Apply additional evidence and conflict checks only to
    # explicit mood-change recommendations.
    if is_mood_change:
        desired_experiences = get_desired_experiences(preferences)
        desired_emotions = get_desired_emotions(preferences)

        if desired_experiences or desired_emotions:
            evidence_count = (
                int(has_experience_tags)
                + int(has_emotion_tags)
            )

            # Keep incomplete records as fallbacks, but prevent
            # unsupported movies from dominating mood recommendations.
            if evidence_count == 0:
                final_score = min(final_score, 0.30)
            elif evidence_count == 1:
                final_score = min(final_score, 0.45)

        if is_positive_mood_change_request(preferences):
            actual_experiences = set(
                get_movie_list(movie, "emotional_experiences")
            )

            if actual_experiences.intersection(
                STRONG_CONFLICT_EXPERIENCES
            ):
                final_score *= 0.75

    # Apply severe-content protection to positive CHANGE and EXPLORE requests.
    if (
        is_positive_mood_change_request(preferences)
        and has_severe_negative_content(movie)
    ):
        final_score = 0.0

    return {
        "final_score": round(final_score, 4),
        "component_scores": {
            key: round(value, 4)
            for key, value in scores.items()
        },
    }


# =====================================================
# 12. RANK MOVIES
# =====================================================


def _diversity_tokens(value):
    """Create a normalized token set from movie text or metadata."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)
    if not isinstance(value, str):
        return set()

    return {
        token.strip(".,!?;:()[]{}\"'")
        for token in value.lower().split()
        if len(token.strip(".,!?;:()[]{}\"'")) >= 3
    }


def _diversity_similarity(first, second):
    """Estimate content similarity using plot, genres and keywords."""
    components = []

    for fields, weight in (
        (("overview", "storyline"), 0.65),
        (("genres",), 0.20),
        (("keywords",), 0.15),
    ):
        first_value = next(
            (getattr(first, field, None) for field in fields
             if getattr(first, field, None)),
            None,
        )
        second_value = next(
            (getattr(second, field, None) for field in fields
             if getattr(second, field, None)),
            None,
        )

        first_tokens = _diversity_tokens(first_value)
        second_tokens = _diversity_tokens(second_value)

        if first_tokens and second_tokens:
            union = first_tokens | second_tokens
            similarity = len(first_tokens & second_tokens) / len(union)
            components.append((similarity, weight))

    if not components:
        return 0.0

    total_weight = sum(weight for _, weight in components)
    return sum(score * weight for score, weight in components) / total_weight


def diversify_ranked_movies(
    ranked_movies,
    top_k,
    diversity_weight=0.05,
    relevance_window=0.03,
):
    """
    Balance relevance and diversity.

    Diversity can reorder only movies whose relevance scores
    are within the configured relevance window.
    """
    if not ranked_movies:
        return []

    remaining = list(ranked_movies)
    selected = []

    while remaining and len(selected) < top_k:
        highest_relevance = max(
            safe_number(item.get("score"), 0.0)
            for item in remaining
        )

        eligible = [
            (index, candidate)
            for index, candidate in enumerate(remaining)
            if safe_number(candidate.get("score"), 0.0)
            >= highest_relevance - relevance_window
        ]

        best_index = eligible[0][0]
        best_score = float("-inf")

        for index, candidate in eligible:
            relevance = safe_number(candidate.get("score"), 0.0)

            redundancy = max(
                (
                    _diversity_similarity(
                        candidate["movie"],
                        chosen["movie"],
                    )
                    for chosen in selected
                ),
                default=0.0,
            )

            adjusted_score = (
                relevance - diversity_weight * redundancy
            )

            if adjusted_score > best_score:
                best_score = adjusted_score
                best_index = index

        selected.append(remaining.pop(best_index))

    return selected


def _matches_mood_change_request(movie, preferences):
    """Check whether movie metadata matches the requested mood change."""

    desired_experiences = get_desired_experiences(preferences)
    desired_emotions = get_desired_emotions(preferences)

    actual_experiences = set(
        get_movie_list(movie, "emotional_experiences")
    )

    actual_emotions = set(
        get_movie_list(movie, "primary_emotions")
        + get_movie_list(movie, "secondary_emotions")
    )

    experience_match = any(
        EXPERIENCE_ALIASES.get(item, {item}).intersection(
            actual_experiences
        )
        for item in desired_experiences
    )

    emotion_match = any(
        EMOTION_ALIASES.get(item, {item}).intersection(
            actual_emotions
        )
        for item in desired_emotions
    )

    if is_positive_mood_change_request(preferences):
        if actual_experiences.intersection(
            STRONG_CONFLICT_EXPERIENCES
        ):
            return False

        if has_severe_negative_content(movie):
            return False

    return experience_match or emotion_match


def rank_movies(
    movies,
    parsed_query=None,
    top_k=DEFAULT_TOP_K,
):
    """Rank movies from highest to lowest relevance."""

    if not movies:
        return []

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            "top_k must be a positive integer."
        )

    ranked_movies = []

    for movie in movies:

        result = calculate_movie_score(
            movie,
            parsed_query,
        )

        ranked_movies.append({
            "movie": movie,
            "score": result["final_score"],
            "component_scores": result["component_scores"],
        })

    ranked_movies.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Exclude zero-score movies for positive CHANGE and EXPLORE requests.
    if is_positive_mood_change_request(parsed_query or {}):
        ranked_movies = [
            item for item in ranked_movies
            if item["score"] > 0
        ]

    # For mood-change requests:
    # - Keep matching emotional metadata.
    # - Allow untagged movies as lower-scored fallbacks.
    # - Reject movies with explicitly conflicting emotional metadata.
    if (
        (
            get_emotion_direction(parsed_query or {}) == "CHANGE"
            or is_positive_mood_change_request(parsed_query or {})
        )
        and (
            get_desired_experiences(parsed_query or {})
            or get_desired_emotions(parsed_query or {})
        )
    ):
        filtered_movies = []

        for item in ranked_movies:
            movie = item["movie"]

            experiences = get_movie_list(
                movie, "emotional_experiences"
            )
            emotions = (
                get_movie_list(movie, "primary_emotions")
                + get_movie_list(movie, "secondary_emotions")
            )

            has_metadata = bool(experiences or emotions)

            matches_request = _matches_mood_change_request(
                movie, parsed_query
            )

            if item["score"] <= 0:
                continue

            if matches_request or not has_metadata:
                filtered_movies.append(item)

        ranked_movies = filtered_movies

    logger.info(
        "Ranked %s movies; returning top %s.",
        len(ranked_movies),
        min(top_k, len(ranked_movies)),
    )

    return diversify_ranked_movies(
        ranked_movies,
        top_k=top_k,
        diversity_weight=0.05,
    )


# =====================================================
# 13. RANKING SUMMARY
# =====================================================

def get_ranking_summary(ranked_movies):
    """Create a readable ranking summary."""

    return [
        {
            "title": getattr(
                item["movie"],
                "title",
                "Unknown",
            ),
            "score": item["score"],
            "component_scores": item["component_scores"],
        }
        for item in ranked_movies
    ]
