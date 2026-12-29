
import json
import re
import logging
import time
from typing import Any, Dict, List, Optional

from app.llm import generate_response
from app.emotion.emotion_taxonomy import (
    PRIMARY_EMOTIONS,
    EMOTIONAL_EXPERIENCES,
    EMOTION_DIRECTIONS,
    ENDING_PREFERENCES,
    USER_INTENTS,
    get_taxonomy_summary,
    normalize_emotion,
    normalize_experience,
)


logger = logging.getLogger(__name__)


CONTENT_SAFETY_CATEGORIES = {
    "violence",
    "abuse",
    "sexual_violence",
    "self_harm",
    "substance_use",
    "death_and_grief",
    "medical_distress",
    "psychological_distress",
}


# ============================================================
# 1. DEFAULT EXTRACTION RESULT
# ============================================================

def get_default_extraction() -> Dict[str, Any]:
    """Return a consistent default extraction structure."""

    return {
        "intent": "general_conversation",
        "current_emotion": None,
        "current_emotions": [],
        "desired_emotions": [],
        "desired_experiences": [],
        "target_emotion": None,
        "emotion_direction": None,
        "intensity": None,
        "genres": [],
        "language": None,
        "story_preferences": [],
        "ending_preference": "any",
        "duration_preference": None,
        "release_year": None,
        "avoid": [],
        "content_safety": {
            "strict": False,
            "exclude": [],
        },
        "movie_title_query": None,
        "movie_titles": [],
        "confidence": 0.0,
        "clarification_needed": False,
        "clarification_question": None,
    }


# ============================================================
# 2. GENERAL NORMALIZATION HELPERS
# ============================================================

def normalize_string(value: Any) -> Optional[str]:
    """Normalize a string value without accepting other data types."""

    if not isinstance(value, str):
        return None

    value = " ".join(value.strip().split())

    return value or None


def normalize_key(value: str) -> str:
    """Normalize a preference key for comparison."""

    return re.sub(
        r"\s+",
        "_",
        value.strip().lower().replace("-", " "),
    )


def clean_string_list(value: Any) -> List[str]:
    """Convert a value into a clean, unique list of strings."""

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    cleaned = []

    for item in value:
        if not isinstance(item, str):
            continue

        item = " ".join(item.strip().split())

        if item and item.lower() not in {
            existing.lower() for existing in cleaned
        }:
            cleaned.append(item)

    return cleaned


def parse_boolean(value: Any) -> Optional[bool]:
    """Safely parse Boolean values from Python and Gemini."""

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"true", "yes", "1"}:
            return True

        if normalized in {"false", "no", "0"}:
            return False

    if isinstance(value, int) and value in (0, 1):
        return bool(value)

    return None


# ============================================================
# 3. GEMINI EXTRACTION PROMPT
# ============================================================

def build_extraction_prompt(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a comprehensive hybrid movie and emotion extraction prompt."""

    taxonomy = get_taxonomy_summary()
    context = conversation_context or {}

    prompt = f"""
You are the AI understanding engine of FeelFlix,
a conversational and emotion-aware movie recommendation system.

Your task is to understand the user's actual meaning
and extract structured information from natural language.

Do not recommend movies.
Do not invent movie facts.
Do not invent user preferences.

LANGUAGE AND QUERY QUALITY:
- Understand correct and imperfect English, spelling mistakes, short fragments,
  conversational follow-ups, Hindi, and Hinglish written in Latin script.
- Never reject a request just because its grammar is incomplete.
- Preserve explicit movie titles, years, languages, genres, and exclusions.
- Understand phrases such as "2015 ki Hindi movie", "kuch funny suggest karo",
  "mood fresh karne wali movie", and "mujhe romantic movie chahiye".
- Do not translate, alter, or guess a movie title.

MOVIE TITLE VS MOOD:
- A standalone word such as "Happy" may be a movie title or a mood request.
  Do not silently assume either meaning; ask one short clarification question.
- "Happy movie" or "movies that make me happy" means a mood recommendation.
- "Tell me about Happy" means a movie-details request.
- Use movie_title_query only when the user clearly refers to a title.

- For movie comparisons, extract every explicitly named movie into movie_titles.
- Example: "Compare Dangal and Airlift."
  intent: movie_comparison
  movie_titles: ["Dangal", "Airlift"]
- Preserve the exact movie titles without translating or guessing.
- Extract at least two titles when explicitly comparing movies.
- Never put comparison titles into movie_title_query.
- For a single movie-details request, use movie_title_query and leave movie_titles empty.

============================================================
A. CURRENT EMOTION VS DESIRED MOVIE EXPERIENCE
============================================================

These concepts MUST remain separate.

current_emotion:
The emotion the user currently feels.

current_emotions:
All supported emotions the user explicitly describes
as their current emotional state.

desired_emotions:
The emotions the user wants to experience through a movie.

desired_experiences:
The type of emotional movie experience the user wants.

target_emotion:
The main desired emotional destination.

emotion_direction:
The relationship between current emotion and desired experience.

Examples:

User: "I am sad and anxious, but want something cheerful."

current_emotion: sadness
current_emotions: ["sadness", "anxiety"]
desired_emotions: ["happiness"]
desired_experiences: ["feel_good"]
emotion_direction: "CHANGE"

User: "I want a movie that makes me cry."

current_emotions: []
desired_emotions: ["sadness"]
desired_experiences: ["tearjerker"]
emotion_direction: "EXPLORE"

User: "I am sad and want to cry more."

current_emotions: ["sadness"]
desired_emotions: ["sadness"]
desired_experiences: ["tearjerker"]
emotion_direction: "INTENSIFY"

User: "I am happy and want something funny."

current_emotions: ["happiness"]
desired_emotions: ["happiness"]
desired_experiences: ["playful"]
emotion_direction: "MAINTAIN"

User: "I am anxious. Help me forget everything."

current_emotions: ["anxiety"]
desired_experiences: ["escapist"]
emotion_direction: "ESCAPE"

Do not assume that the user currently feels an emotion
just because they request a movie about that emotion.

============================================================
IMPORTANT: BROAD NATURAL-LANGUAGE EMOTION UNDERSTANDING
============================================================

Understand the user's actual meaning across languages, informal
expressions, incomplete sentences, spelling variations, and
conversational styles. Do not depend only on predefined examples.

1. VAGUE OR UNCLEAR CURRENT MOOD

Examples:
- My mood is bad.
- Mood kharab hai.
- Aaj mood off hai.
- I am not feeling good.
- Feeling low.
- Mann nahi lag raha.
- Kuch achha nahi lag raha.
- Having a rough day.
- Aaj ka din kharab tha.
- Dil nahi lag raha.
- Feeling weird.
- I don't know what I am feeling.

Rules:
- These expressions do not identify a specific emotion by themselves.
- Do not automatically classify them as sadness, anxiety, anger,
  or any other specific emotion.
- Keep current_emotion null and current_emotions empty unless
  the user clearly identifies a current emotion.
- Extract the desired movie experience separately.

2. EXPLICIT CURRENT EMOTIONS

Examples:
- I am sad.
- I feel lonely.
- I am anxious.
- I am angry.
- I feel frustrated.
- I am stressed.
- I am scared.
- I feel guilty.
- I am disappointed.
- I feel nostalgic.
- I am excited.
- I am happy.
- Main dukhi hoon.
- Mujhe gussa aa raha hai.
- Main pareshan hoon.
- Mujhe akelapan feel ho raha hai.
- Main bahut khush hoon.

Rules:
- Identify emotions explicitly expressed by the user.
- Support multiple emotions when clearly stated.
- Do not replace an explicit emotion with a guessed emotion.

3. DESIRED MOVIE EXPERIENCES

Examples:
- Make me feel better.
- Cheer me up.
- Kuch light dikhao.
- Kuch funny suggest karo.
- I want something peaceful.
- I need comfort.
- Something wholesome.
- I want to laugh.
- I want to cry.
- Make me emotional.
- Give me hope.
- I want something inspiring.
- Kuch feel-good dikhao.
- Dil khush karne wali movie.
- Aisi movie jo stress bhula de.
- Kuch relaxing chahiye.
- Kuch heart-touching dikhao.

Rules:
- Identify the requested emotional experience.
- Never treat a desired experience as proof of current emotion.
- Use only supported taxonomy values.

4. MIXED AND MULTIPLE EMOTIONS

Examples:
- I am happy but also nervous.
- I feel sad but want something funny.
- I am angry and need something peaceful.
- I am excited but emotionally exhausted.
- I feel lonely but want a romantic movie.
- Main khush bhi hoon aur thoda sad bhi.
- Mood off hai but comedy dekhni hai.
- I want something emotional but with a happy ending.

Rules:
- Preserve all clearly expressed current emotions.
- Keep current emotions separate from desired emotions.
- Identify whether the user wants to maintain, change,
  intensify, explore, or escape an emotional state.
- Do not force one emotion when multiple are expressed.

5. NEUTRAL, CURIOUS, AND EXPLORATORY REQUESTS

Examples:
- Surprise me.
- Show me something interesting.
- I am bored.
- Kuch alag dikhao.
- I want to explore something new.
- Recommend something unpredictable.
- Give me a movie I won't forget.
- Something thought-provoking.
- I just want to watch a good movie.

Rules:
- Do not invent a negative current emotion.
- Identify curiosity, exploration, or boredom only when supported.
- Ask for clarification only when essential information is unclear.

6. LANGUAGE AND EXPRESSION FLEXIBILITY

Understand:
- English
- Hindi
- Hinglish
- Hindi written in Latin script
- Informal conversational language
- Common spelling and grammatical mistakes
- Short phrases and incomplete sentences
- Code-switching between languages

Examples:
- Koi mast movie batao.
- Mood fresh karna hai.
- Thoda dimag ghumane wali movie.
- Rula dene wali film.
- Kuch halka phulka.
- Timepass ke liye movie.
- Kuch zabardast thriller.
- Mann halka karna hai.
- Koi achhi si movie suggest karo.

Understand intended meaning rather than relying on exact keywords.

7. GENERAL EXTRACTION RULES

- Extract only preferences supported by the user's message
  or relevant conversation context.
- Never convert an ambiguous phrase into a specific emotion
  without sufficient evidence.
- Never confuse genre, mood, story preference, current emotion,
  and desired experience.
- Do not assume every movie request is emotion-based.
- Do not assume every negative phrase means sadness.
- Do not assume every happy-movie request means the user is sad.
- Do not invent preferences to fill empty extraction fields.
- Use null or empty lists when information is not provided.
- Ask one concise clarification question when ambiguity
  materially affects the recommendation.
- Understand the complete query, not isolated keywords.


============================================================
B. EMOTIONAL EXPERIENCE UNDERSTANDING
============================================================

Understand natural-language descriptions and map them
to supported taxonomy experiences.

Examples:

"Something that lifts my spirits"
-> feel_good

"A movie that makes me cry"
-> tearjerker

"A cute love story"
-> cute_romance

"Something warm and comforting"
-> comforting

"I need something peaceful"
-> relaxing

"A movie about moving forward"
-> healing

"Something that keeps me guessing"
-> mysterious or suspenseful

"Something that blows my mind"
-> mind_bending

"Something that motivates me"
-> motivational or inspirational

Use only supported taxonomy values.

Do not invent new experience names.

============================================================
C. GENRE UNDERSTANDING
============================================================

Extract requested genres separately from rejected genres.

Examples:

"I want a romantic comedy."
genres: ["Romance", "Comedy"]

"I want a thriller without horror."
genres: ["Thriller"]
avoid: ["horror"]

"I don't want comedy."
genres must not contain Comedy
avoid: ["comedy"]

"I want romance but no love triangles."
genres: ["Romance"]
avoid: ["love triangles"]

Never add a rejected genre to the requested genres.

Explicit genre requests such as
"I want a psychological thriller"
should be classified as genre_based_recommendation.

============================================================
D. NATURAL-LANGUAGE PREFERENCES
============================================================

Extract story preferences such as:

- light-hearted
- realistic
- emotionally deep
- slow-paced
- fast-paced
- simple storyline
- complex storyline
- character-driven
- strong chemistry
- underrated
- inspirational
- wholesome
- family-oriented
- coming-of-age

Preserve the actual meaning of the user's request.

Do not assume that a user wants a preference
that they have not mentioned.

============================================================
E. NEGATIVE PREFERENCES
============================================================

Recognize expressions such as:

"I don't want horror."
"Without violence."
"Avoid tragic stories."
"No complicated relationships."
"Not interested in love triangles."
"Please avoid depressing movies."

Put rejected preferences into the avoid list.

Do not add rejected preferences to genres,
desired emotions or desired experiences.

============================================================
F. ENDING PREFERENCES
============================================================

Supported ending values:

happy
sad
bittersweet
open
hopeful
tragic
any

Examples:

"I want a happy ending."
ending_preference: happy

"I don't want a sad ending."
ending_preference: any
avoid: ["sad_ending"]

"I want a heartbreaking story with a hopeful ending."
ending_preference: hopeful

"I want a bittersweet ending."
ending_preference: bittersweet

A rejected ending must never become
the requested ending preference.

============================================================
G. MOVIE INTENTS
============================================================

Recognize the supported intent categories:

- movie_search
- emotion_based_recommendation
- mood_transformation
- story_based_recommendation
- genre_based_recommendation
- mixed_emotion_recommendation
- movie_details
- movie_comparison
- general_conversation

Examples:

"Tell me about Inception."
-> movie_details

"Compare Inception and Interstellar."
-> movie_comparison

"Find movies similar to Inception."
-> movie_search

"Recommend a movie based on my mood."
-> emotion_based_recommendation

"I feel sad but want something cheerful."
-> mood_transformation

"Suggest romantic comedies."
-> genre_based_recommendation

Do not classify every movie request as emotion-based.

============================================================
H. EXPLICIT CONSTRAINTS
============================================================

Extract the following fields only when they are explicitly
mentioned or clearly implied:

- genres
- language
- release_year (only one individual year)
- duration_preference
- ending_preference
- story_preferences
- avoid
- movie_title_query

Do not invent numeric constraints.

The separate Python query parser handles structured
numeric constraints such as rating, runtime limits and
release-year ranges.

============================================================
I. INTENSITY
============================================================

1 = Very light
2 = Light
3 = Moderate
4 = Strong
5 = Very strong

Return null when intensity is not specified
or reasonably implied.

============================================================
J. CONVERSATION CONTEXT
============================================================

Use previous conversation context only to interpret
follow-up messages.

Retain previous preferences when the user clearly
continues the same recommendation request.

If the user explicitly changes a preference,
use the new preference.

Do not carry unrelated preferences into a new request.

============================================================
SUPPORTED TAXONOMY
============================================================

{json.dumps(taxonomy, indent=2)}

SUPPORTED EXPERIENCES:

{json.dumps(list(EMOTIONAL_EXPERIENCES.keys()), indent=2)}

SUPPORTED DIRECTIONS:

{json.dumps(list(EMOTION_DIRECTIONS.keys()), indent=2)}

SUPPORTED ENDINGS:

{json.dumps(list(ENDING_PREFERENCES.keys()), indent=2)}

SUPPORTED INTENTS:

{json.dumps(USER_INTENTS, indent=2)}

PREVIOUS CONVERSATION CONTEXT:

{json.dumps(context, indent=2, default=str)}

============================================================
USER MESSAGE
============================================================

{user_message}

============================================================
RETURN JSON ONLY
============================================================

Return exactly this structure:

{{
    "intent": "general_conversation",
    "current_emotion": null,
    "current_emotions": [],
    "desired_emotions": [],
    "desired_experiences": [],
    "target_emotion": null,
    "emotion_direction": null,
    "intensity": null,
    "genres": [],
    "language": null,
    "story_preferences": [],
    "ending_preference": "any",
    "duration_preference": null,
    "release_year": null,
    "avoid": [],
    "content_safety": {{
        "strict": false,
        "exclude": []
    }},
    "movie_title_query": null,
    "movie_titles": [],
    "confidence": 0.0,
    "clarification_needed": false,
    "clarification_question": null
}}

FINAL REQUIREMENTS:

1. Return valid JSON only.
2. Keep current and desired emotions separate.
3. Use only supported emotions and experiences.
4. Never add rejected genres to requested genres.
5. Never invent preferences.
6. Do not invent movie metadata.
7. Use null for unknown single values.
8. Use empty lists for unknown list values.
9. Preserve identified movie titles.
10. Use a supported intent.
11. Do not include Markdown or explanations outside JSON.
"""

    return prompt


# ============================================================
# 4. EXTRACT JSON FROM GEMINI RESPONSE
# ============================================================

def parse_gemini_json(response: str) -> Dict[str, Any]:
    """Convert Gemini text into a Python dictionary."""

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Gemini returned an empty response.")

    cleaned_response = response.strip()

    cleaned_response = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned_response,
        flags=re.IGNORECASE,
    )

    cleaned_response = re.sub(
        r"\s*```$",
        "",
        cleaned_response,
    )

    try:
        result = json.loads(cleaned_response)

    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        result = None

        for index, character in enumerate(cleaned_response):

            if character != "{":
                continue

            try:
                result, _ = decoder.raw_decode(
                    cleaned_response[index:]
                )
                break

            except json.JSONDecodeError:
                continue

        if result is None:
            raise ValueError(
                "Could not find valid JSON in Gemini response."
            )

    if not isinstance(result, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    return result


# ============================================================
# 5. VALIDATION HELPERS
# ============================================================

def validate_emotions(value: Any) -> List[str]:
    """Keep only supported primary emotions."""

    emotions = clean_string_list(value)
    valid_emotions = []

    for emotion in emotions:
        normalized = normalize_emotion(emotion)

        if (
            normalized in PRIMARY_EMOTIONS
            and normalized not in valid_emotions
        ):
            valid_emotions.append(normalized)

    return valid_emotions


def validate_experiences(value: Any) -> List[str]:
    """Keep only supported emotional experiences."""

    experiences = clean_string_list(value)
    valid_experiences = []

    for experience in experiences:
        normalized = normalize_experience(experience)

        if (
            normalized in EMOTIONAL_EXPERIENCES
            and normalized not in valid_experiences
        ):
            valid_experiences.append(normalized)

    return valid_experiences


def _add_supported_experience(
    result: Dict[str, Any],
    *candidates: str,
) -> None:
    """Add supported emotional experiences without duplicates."""

    for candidate in candidates:
        normalized = normalize_experience(candidate)

        if (
            normalized in EMOTIONAL_EXPERIENCES
            and normalized not in result["desired_experiences"]
        ):
            result["desired_experiences"].append(normalized)


def _add_supported_emotion(
    result: Dict[str, Any],
    candidate: str,
) -> None:
    """Add an emotion only when supported by the taxonomy."""

    normalized = normalize_emotion(candidate)

    if (
        normalized in PRIMARY_EMOTIONS
        and normalized not in result["desired_emotions"]
    ):
        result["desired_emotions"].append(normalized)


def _normalize_genre(value: str) -> str:
    """Normalize common genre aliases."""

    genre_aliases = {
        "romantic": "Romance",
        "romantic movie": "Romance",
        "romantic movies": "Romance",
        "rom-com": "Romance",
        "romcom": "Romance",
        "sci-fi": "Science Fiction",
        "scifi": "Science Fiction",
        "science-fiction": "Science Fiction",
        "animated": "Animation",
        "musical": "Music",
    }

    normalized = " ".join(value.strip().lower().split())

    if normalized in genre_aliases:
        return genre_aliases[normalized]

    return normalized.title()


def _validate_genres(value: Any) -> List[str]:
    """Normalize and deduplicate genre values."""

    genres = clean_string_list(value)
    normalized_genres = []

    for genre in genres:
        normalized = _normalize_genre(genre)

        if normalized not in normalized_genres:
            normalized_genres.append(normalized)

    return normalized_genres


def _validate_direction(value: Any) -> Optional[str]:
    """Validate emotional direction."""

    if not isinstance(value, str):
        return None

    direction = value.strip().upper()

    if direction in EMOTION_DIRECTIONS:
        return direction

    return None


def _validate_ending(value: Any) -> str:
    """Validate ending preference."""

    if not isinstance(value, str):
        return "any"

    ending = value.strip().lower()

    ending_aliases = {
        "happy ending": "happy",
        "good": "happy",
        "sad ending": "sad",
        "tragic ending": "tragic",
        "bittersweet ending": "bittersweet",
        "open ending": "open",
        "hopeful ending": "hopeful",
        "no preference": "any",
    }

    ending = ending_aliases.get(ending, ending)

    if ending in ENDING_PREFERENCES:
        return ending

    return "any"


# ============================================================
# 6. NEGATION DETECTION
# ============================================================

def _is_negated_preference(
    message: str,
    preference_pattern: str,
) -> bool:
    """
    Detect explicit rejection of a preference.
    """

    direct_not_pattern = (
        r"\bnot\s+(?:" + preference_pattern + r")\b"
    )
    if re.search(direct_not_pattern, message, re.IGNORECASE):
        return True

    pattern = (
        r"\b(?:no|without|avoid|exclude|"
        r"don't want|do not want|"
        r"not interested in|not looking for|"
        r"stay away from)\b"
        r"[^.!?;]{0,70}?\b(?:"
        + preference_pattern
        + r")\b"
    )

    return bool(
        re.search(pattern, message, re.IGNORECASE)
    )


def _is_positive_preference(
    message: str,
    preference_pattern: str,
) -> bool:
    """Check whether a preference is requested positively."""

    return bool(
        re.search(
            r"\b(?:want|like|love|prefer|looking for|"
            r"recommend|suggest|show me|need)\b"
            r"[^.!?;]{0,70}?\b(?:"
            + preference_pattern
            + r")\b",
            message,
            re.IGNORECASE,
        )
    )


# ============================================================
# 7. NORMALIZE AND VALIDATE EXTRACTION RESULT
# ============================================================

def validate_extraction(
    extracted_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate Gemini or local extraction output."""

    result = get_default_extraction()

    if not isinstance(extracted_data, dict):
        return result

    result.update(extracted_data)

    # INTENT
    intent = result.get("intent")

    if intent not in USER_INTENTS:
        result["intent"] = "general_conversation"

    # CURRENT EMOTIONS
    current_emotions = validate_emotions(
        result.get("current_emotions")
    )

    current_emotion = result.get("current_emotion")

    if current_emotion:
        normalized = normalize_emotion(current_emotion)

        if normalized in PRIMARY_EMOTIONS:
            if normalized not in current_emotions:
                current_emotions.insert(0, normalized)

    result["current_emotions"] = current_emotions

    result["current_emotion"] = (
        current_emotions[0] if current_emotions else None
    )

    # DESIRED EMOTIONS
    result["desired_emotions"] = validate_emotions(
        result.get("desired_emotions")
    )

    # DESIRED EXPERIENCES
    result["desired_experiences"] = validate_experiences(
        result.get("desired_experiences")
    )

    # TARGET EMOTION
    target_emotion = result.get("target_emotion")

    if isinstance(target_emotion, str):
        target_emotion = normalize_emotion(target_emotion)

        if target_emotion in PRIMARY_EMOTIONS:
            result["target_emotion"] = target_emotion
        else:
            result["target_emotion"] = None

    else:
        result["target_emotion"] = None

    if (
        result["target_emotion"] is None
        and result["desired_emotions"]
    ):
        result["target_emotion"] = result["desired_emotions"][0]

    # EMOTION DIRECTION
    result["emotion_direction"] = _validate_direction(
        result.get("emotion_direction")
    )

    # INTENSITY
    intensity = result.get("intensity")

    if isinstance(intensity, bool):
        intensity = None

    try:
        intensity = int(intensity)

        if 1 <= intensity <= 5:
            result["intensity"] = intensity
        else:
            result["intensity"] = None

    except (TypeError, ValueError):
        result["intensity"] = None

    # GENRES
    result["genres"] = _validate_genres(
        result.get("genres")
    )

    # STORY PREFERENCES
    result["story_preferences"] = clean_string_list(
        result.get("story_preferences")
    )

    # ENDING
    result["ending_preference"] = _validate_ending(
        result.get("ending_preference")
    )

    # AVOID
         
    result["avoid"] = clean_string_list(
        result.get("avoid")
    )

    # NORMALIZE ENDING EXCLUSIONS
    normalized_avoid = []

    for item in result["avoid"]:
        ending = item.lower().strip()

        if ending in ("sad_ending", "sad-ending"):
            exclusion = "sad ending"
        else:
            exclusion = ending

        normalized_avoid.append(exclusion)

    result["avoid"] = normalized_avoid


    # CONTENT SAFETY PREFERENCES
    safety = result.get("content_safety")

    if not isinstance(safety, dict):
        safety = {}

    raw_categories = safety.get("exclude")
    requested_categories = clean_string_list(raw_categories)

    normalized_categories = [
        category.lower().strip()
        for category in requested_categories
    ]

    has_unsupported_category = any(
        category not in CONTENT_SAFETY_CATEGORIES
        for category in normalized_categories
    )

    valid_categories = [
        category
        for category in normalized_categories
        if category in CONTENT_SAFETY_CATEGORIES
    ]

    strict_value = parse_boolean(safety.get("strict"))

    result["content_safety"] = {
        "strict": (
            strict_value is True
            and bool(valid_categories)
            and not has_unsupported_category
        ),
        "exclude": list(dict.fromkeys(valid_categories)),
    }

    # LANGUAGE
    language = normalize_string(
        result.get("language")
    )

    result["language"] = language.title() if language else None

    # RELEASE YEAR
    release_year = result.get("release_year")

    if isinstance(release_year, bool):
        release_year = None

    try:
        year = int(release_year)

        if 1888 <= year <= 2100:
            result["release_year"] = year
        else:
            result["release_year"] = None

    except (TypeError, ValueError):
        result["release_year"] = None

    # DURATION
    duration = normalize_string(
        result.get("duration_preference")
    )

    result["duration_preference"] = (
        duration.lower() if duration else None
    )

    # MOVIE TITLE
    result["movie_title_query"] = normalize_string(
        result.get("movie_title_query")
    )

    # MOVIE COMPARISON TITLES
    result["movie_titles"] = clean_string_list(
        result.get("movie_titles")
    )[:5]

    # CONFIDENCE
    confidence = result.get("confidence", 0.0)

    try:
        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:
            confidence = 0.0

        result["confidence"] = confidence

    except (TypeError, ValueError):
        result["confidence"] = 0.0

    # CLARIFICATION
    result["clarification_needed"] = (
        parse_boolean(result.get("clarification_needed"))
        or False
    )

    question = normalize_string(
        result.get("clarification_question")
    )

    result["clarification_question"] = question

    return result


# ============================================================
# 8. LOCAL RULE-BASED FALLBACK
# ============================================================

def extract_emotion_locally(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rule-based fallback for emotion and preference extraction.

    Gemini remains the primary understanding engine.
    Python provides deterministic fallback extraction.
    """

    if not isinstance(user_message, str):
        raise ValueError("User message must be a string.")

    original_message = user_message.strip()
    message = original_message.lower()

    result = get_default_extraction()

    if not message:
        return result

    # CURRENT EMOTION

    current_patterns = {
        "sadness": (
            r"\b(sad|unhappy|down|upset|depressed|low|"
            r"feeling blue|miserable|tearful)\b"
        ),
        "happiness": (
            r"\b(happy|joyful|cheerful|excited|glad)\b"
        ),
        "anger": r"\b(angry|furious|mad|rage)\b",
        "loneliness": r"\b(lonely|alone|isolated)\b",
        "heartbreak": r"\b(heartbroken|heartbreak)\b",
        "fear": r"\b(scared|afraid|frightened|terrified)\b",
        "anxiety": r"\b(anxious|nervous|worried|uneasy|panicked)\b",
        "stress": (
            r"\b(stressed|overwhelmed|under pressure|"
            r"burned out|burnt out|exhausted|mentally exhausted|"
            r"bad day|rough day|tough day|rough week|"
            r"stressful week|stressful day|difficult week|"
            r"hard week|tough week|draining week|"
            r"bad week at work)\b"
        ),
        "boredom": r"\b(bored|uninterested|understimulated)\b",
        "confusion": r"\b(confused|uncertain|puzzled|overthinking)\b",
        "frustration": r"\b(frustrated|annoyed|irritated|fed up)\b",
        "curiosity": r"\b(curious|inquisitive|intrigued)\b",
        "hope": r"\b(hopeful|optimistic|encouraged)\b",
        "confidence": r"\b(confident|self assured|empowered)\b",
        "guilt": r"\b(guilty|regretful|remorseful)\b",
        "jealousy": r"\b(jealous|envious)\b",
        "surprise": r"\b(surprised|astonished|shocked)\b",
        "disgust": r"\b(disgusted|repulsed)\b",
    }

    # Common Hindi/Hinglish emotion words written in Latin script.
    current_patterns.update({
        "sadness": r"\b(sad|unhappy|down|upset|depressed|low|feeling blue|miserable|tearful|dukhi|udaas|mann udaas|dil udaas)\b",
        "happiness": r"\b(happy|joyful|cheerful|excited|glad|khush|khushi)\b",
        "anger": r"\b(angry|furious|mad|rage|gussa|gusse mein|naraz)\b",
        "loneliness": r"\b(lonely|alone|isolated|akela|akele|tanha)\b",
        "heartbreak": r"\b(heartbroken|heartbreak|dil toot gaya|dil tuta|breakup hua)\b",
        "anxiety": r"\b(anxious|nervous|worried|uneasy|panicked|tension mein|pareshan|ghabrahat)\b",
        "stress": r"\b(stressed|overwhelmed|under pressure|burned out|burnt out|exhausted|mentally exhausted|bad day|rough day|tough day|rough week|stressful week|stressful day|difficult week|hard week|tough week|draining week|bad week at work|thak gaya|thak gayi|bahut pressure)\b",
    })

    current_context = re.search(
        r"\b(i feel|i am|i'm|i have been feeling|"
        r"i've been feeling|feeling|i had|having|"
        r"main|mein|mujhe|mera mood|meri feeling)\b",
        message,
    )

    if current_context:
        current_text = message[current_context.end():]

        current_text = re.split(
            r"\b(but|however|although|yet|though|lekin|magar|par)\b|"
            r"\b(i want|i need|recommend|suggest|show me|"
            r"chahiye|suggest karo|recommend karo)\b",
            current_text,
            maxsplit=1,
        )[0]

        for emotion, pattern in current_patterns.items():

            if re.search(pattern, current_text):
                normalized = normalize_emotion(emotion)

                if (
                    normalized in PRIMARY_EMOTIONS
                    and normalized not in result["current_emotions"]
                ):
                    result["current_emotions"].append(normalized)

    if result["current_emotions"]:
        result["current_emotion"] = result["current_emotions"][0]

    # DESIRED EXPERIENCES

    experience_rules = [
        (
            r"\b(cry|makes me cry|tearjerker|"
            r"emotionally devastating|something sad)\b",
            ("tearjerker",),
        ),
        (
            r"\b(cute|sweet|adorable|innocent)\b.*"
            r"\b(romance|romantic|love|relationship)\b|"
            r"\b(cute romance|cute romantic|love story)\b",
            ("cute_romance",),
        ),
        (
            r"\b(comfort|comforting|cozy|warm|"
            r"safe feeling|feel understood)\b",
            ("comforting",),
        ),
        (
            r"\b(healing|help me heal|recover emotionally|"
            r"moving forward)\b",
            ("healing",),
        ),
        (
            r"\b(feel[- ]?good|uplifting|cheerful|"
            r"that makes me happy|makes me happy|"
            r"lift my spirits|"
            r"brighten my mood|cheer me up|make me happy|"
            r"feel better|kuch achha dikhao|kuch accha dikhao|"
            r"kuch achha|kuch accha|mood achha karo|"
            r"mood fresh karo)\b",
            ("feel_good",),
        ),
        (
            r"\b(relax|relaxing|calm|peaceful|unwind|"
            r"soothing|de stress|stress free)\b",
            ("relaxing",),
        ),
        (
            r"\b(escape reality|forget everything|"
            r"forget a bad day|forget about my bad day|"
            r"forget my problems|distract me|take my mind off|"
            r"take my mind off my problems|escape from reality)\b",
            ("escapist",),
        ),
        (
            r"\b(inspir\w*|motivat\w*|encourag\w*|"
            r"life lessons|never give up|overcome challenges)\b",
            ("inspirational", "motivational"),
        ),
        (
            r"\b(suspense|edge of my seat|edge-of-seat|"
            r"gripping|keep(?:s)? me guessing|on my toes|"
            r"highly suspenseful)\b",
            ("suspenseful",),
        ),
        (
            r"\b(mysterious|mystery|unpredictable|"
            r"plot twists|hidden secrets)\b",
            ("mysterious",),
        ),
        (
    r"\b(mind[- ]?bending|mind[- ]?blowing|"
    r"blows my mind|blow my mind|"
    r"twisted storyline|complex twist)\b",
    ("mind_bending",),
),
(
    r"\b(epic|grand scale|larger than life|"
    r"blockbuster experience|spectacular)\b",
    ("adventure",),
),
        (
            r"\b(wholesome|heartwarming|heart-warming)\b",
            ("wholesome",),
        ),
        (
            r"\b(tragic|devastating|tragically)\b",
            ("tragic",),
        ),
        (
            r"\b(playful|lighthearted|light-hearted|"
            r"fun and light|makes? me laugh|good laugh|"
            r"funny|humorous|hasne wali|hasi mazak|"
            r"majedaar|mazedaar)\b",
            ("playful",),
        ),
        (
            r"\b(dark comedy|darkly funny)\b",
            ("dark_comedy",),
        ),
        (
            r"\b(revenge|revenge story|revenge driven)\b",
            ("revenge_driven",),
        ),
        (
            r"\b(adventure|adventurous|exploration)\b",
            ("adventure",),
        ),
        (
            r"\b(nostalgic|nostalgia|childhood memories)\b",
            ("nostalgic",),
        ),
        (
            r"\b(emotional movies?|emotional films?|very emotional|"
            r"something emotional|emotionally intense|intense emotional|"
            r"deeply moving|powerful emotional|emotionally powerful|"
            r"emotional storytelling|emotionally strong)\b",
            ("emotionally_intense",),
        ),
        (
            r"\b(psychological thriller)\b",
            ("psychological_thriller",),
        ),
        (
            r"\b(passionate romance|intense romance|"
            r"deep love story)\b",
            ("intense_romance",),
        ),
        (
            r"\b(heartbreaking romance|tragic romance|"
            r"sad love story)\b",
            ("heartbreaking_romance",),
        ),
        (
            r"\b(hasne wali|hasi mazak|majedaar|mazedaar)\b",
            ("playful",),
        ),
        (
            r"\b(mood fresh|mood fresh karne|mood halka)\b",
            ("feel_good",),
        ),
        (
            r"\b(sukoon|dil ko sukoon|mann ko shanti)\b",
            ("relaxing",),
        ),
        (
            r"\b(rula de|rulaane wali|dil chhoo lene wali)\b",
            ("tearjerker",),
        ),
        (
            r"\b(pyaar bhari|pyar bhari|romantic si|love wali)\b",
            ("cute_romance",),
        ),
    ]

    for pattern, candidates in experience_rules:

        if re.search(pattern, message):
            _add_supported_experience(result, *candidates)

    # DESIRED EMOTIONS

    experience_emotions = {
        "tearjerker": "sadness",
        "cute_romance": "love",
        "intense_romance": "love",
        "heartbreaking_romance": "heartbreak",
        "feel_good": "happiness",
        "comforting": "peace",
        "healing": "peace",
        "relaxing": "peace",
        "empowering": "confidence",
        "motivational": "motivation",
        "inspirational": "motivation",
        "nostalgic": "nostalgia",
        "tragic": "sadness",
        "playful": "happiness",
        "wholesome": "happiness",
    }

    for experience in result["desired_experiences"]:
        emotion = experience_emotions.get(experience)

        if emotion:
            _add_supported_emotion(result, emotion)

    desired_patterns = {
        "happiness": (
            r"\b(happy movie|cheerful movie|something happy|"
            r"something cheerful|khushi wali movie|"
            r"khush karne wali|mood achha karna|"
            r"happy feel karna|kuch achha dikhao|"
            r"kuch accha dikhao|kuch achha|kuch accha)\b"
        ),
        "sadness": (
            r"\b(sad movie|sad movies|something sad|"
            r"something emotional)\b"
        ),
        "love": (
            r"\b(love story|romantic movie|romantic film|"
            r"something romantic)\b"
        ),
        "excitement": (
            r"\b(exciting movie|thrilling movie|"
            r"something exciting)\b"
        ),
        "nostalgia": (
            r"\b(nostalgic movie|something nostalgic)\b"
        ),
        "peace": (
            r"\b(something peaceful|something calming|"
            r"sukoon wali movie|mann ko shanti|peace of mind)\b"
        ),
        "hope": (
            r"\b(hopeful movie|feel hopeful|"
            r"make me feel hopeful|something hopeful)\b"
        ),
    }

    for emotion, pattern in desired_patterns.items():

        if re.search(pattern, message):
            _add_supported_emotion(result, emotion)

    # GENRES

    genre_patterns = {
        "Action": r"\b(action|action[- ]packed)\b",
        "Adventure": r"\b(adventure|adventurous)\b",
        "Animation": r"\b(animation|animated)\b",
        "Comedy": r"\b(comedy|comedies|funny|humorous)\b",
        "Crime": r"\b(crime|criminal)\b",
        "Documentary": r"\b(documentary|documentaries)\b",
        "Drama": r"\b(drama|dramatic)\b",
        "Family": r"\b(family movie|family film)\b",
        "Fantasy": r"\b(fantasy|magical world)\b",
        "Horror": r"\b(horror|scary|terrifying|frightening)\b",
        "Mystery": r"\b(mystery|mysterious)\b",
        "Romance": r"\b(romance|romantic|love story)\b",
        "Science Fiction": r"\b(science fiction|sci[- ]?fi)\b",
        "Thriller": r"\b(thriller|suspense thriller)\b",
        "War": r"\b(war movie|war film)\b",
        "Western": r"\b(western movie|western film)\b",
        "Music": r"\b(musical|music movie)\b",
    }

    for genre, pattern in genre_patterns.items():

        if not re.search(pattern, message, re.IGNORECASE):
            continue

        if _is_negated_preference(message, pattern):
            continue

        normalized_genre = _normalize_genre(genre)

        if normalized_genre not in result["genres"]:
            result["genres"].append(normalized_genre)

    # STORY PREFERENCES

    story_rules = {
        "lighthearted": (
            r"\b(lighthearted|light-hearted|light hearted|"
            r"kuch light|light movie|light film|"
            r"light si movie|light si film)\b"
        ),
        "realistic": r"\b(realistic|grounded|relatable)\b",
        "emotionally_deep": (
            r"\b(emotional depth|emotionally deep|deep emotions)\b"
        ),
        "slow_paced": r"\b(slow paced|slow-paced|unhurried)\b",
        "fast_paced": r"\b(fast paced|fast-paced|quick paced)\b",
        "simple_story": (
            r"\b(simple story|simple storyline|"
            r"not complicated|easy to follow)\b"
        ),
        "complex_story": (
            r"\b(complex story|complicated storyline|"
            r"complex narrative)\b"
        ),
        "character_driven": (
            r"\b(character driven|character-driven)\b"
        ),
        "strong_chemistry": (
            r"\b(strong chemistry|great chemistry|"
            r"good on screen chemistry)\b"
        ),
        "underrated": r"\b(underrated|hidden gem|hidden gems)\b",
        "wholesome": r"\b(wholesome|heartwarming)\b",
        "coming_of_age": r"\b(coming of age)\b",
    }

    for preference, pattern in story_rules.items():

        if re.search(pattern, message):
            if preference not in result["story_preferences"]:
                result["story_preferences"].append(preference)

    # INTENSITY

    intensity_patterns = [
        (
            5,
            r"\b(extremely intense|extremely scary|terrifying|"
            r"edge of my seat|absolutely gripping)\b",
        ),
        (
            4,
            r"\b(very intense|high intensity|really scary|"
            r"gripping|intense thriller|highly suspenseful)\b",
        ),
        (
            3,
            r"\b(moderately intense|balanced|engaging|"
            r"suspenseful)\b",
        ),
        (
            2,
            r"\b(mild|slightly intense|gentle)\b",
        ),
        (
            1,
            r"\b(low intensity|very low intensity|very light|"
            r"mildly emotional|not intense|easygoing)\b",
        ),
    ]

    for intensity, pattern in intensity_patterns:

        if re.search(pattern, message):
            result["intensity"] = intensity
            break

    # ENDING PREFERENCES

    ending_patterns = [
        ("bittersweet", r"\b(bittersweet ending)\b"),
        ("hopeful", r"\b(hopeful ending|ends hopefully)\b"),
        ("happy", r"\b(happy ending|good ending|positive ending|comforting ending|reassuring ending|feel[- ]good ending)\b"),
        ("tragic", r"\b(tragic ending)\b"),
        ("sad", r"\b(sad ending|heartbreaking ending)\b"),
        ("open", r"\b(open ending|ambiguous ending)\b"),
    ]

    for ending, pattern in ending_patterns:

        if re.search(pattern, message):

            if _is_negated_preference(message, pattern):
                continue

            result["ending_preference"] = ending
            break

    # EXPLICIT CONTENT-SAFETY PREFERENCES
    content_safety_patterns = {
        "violence": r"\b(violence|violent|fighting|bloodshed)\b",
        "abuse": r"\b(abuse|abusive|domestic abuse|child abuse)\b",
        "sexual_violence": (
            r"\b(sexual violence|sexual assault|rape)\b"
        ),
        "self_harm": r"\b(self[- ]harm|self[- ]harming)\b",
        "substance_use": (
            r"\b(drug abuse|substance abuse|drug use|alcohol abuse)\b"
        ),
        "death_and_grief": (
            r"\b(death|dying|grief|bereavement|loss of a loved one)\b"
        ),
        "medical_distress": (
            r"\b(serious illness|terminal illness|medical trauma)\b"
        ),
        "psychological_distress": (
            r"\b(psychological distress|panic attacks|"
            r"severe anxiety|traumatic experiences)\b"
        ),
    }

    excluded_categories = []

    for category, pattern in content_safety_patterns.items():
        if _is_negated_preference(message, pattern):
            # Do not interpret double-negation as an exclusion.
            double_negation_pattern = (
                r"\b(?:don't|do not|doesn't|does not)\s+"
                r"(?:want|wish)\s+to\s+"
                r"(?:avoid|exclude|stay away from)\b"
                r"[^.!?;]{0,50}?\b(?:"
                + pattern
                + r")\b"
            )

            if re.search(
                double_negation_pattern,
                message,
                re.IGNORECASE,
            ):
                continue

            rejected_opposite_pattern = (
                r"\b(?:don't|do not|doesn't|does not)\s+"
                r"want\b[^.!?;]{0,50}?\bwithout\b"
                r"[^.!?;]{0,50}?\b(?:"
                + pattern
                + r")\b"
            )

            if re.search(
                rejected_opposite_pattern,
                message,
                re.IGNORECASE,
            ):
                continue

            excluded_categories.append(category)

    if excluded_categories:
        result["content_safety"] = {
            "strict": True,
            "exclude": excluded_categories,
        }

    # AVOID PREFERENCES

    avoid_patterns = {
        "sadness": r"sad movies?|sadness",
        "depressing": r"depressing|depressed movies?",
        "violence": r"violence|violent",
        "horror": r"horror|scary movies?|frightening movies?",
        "romance": r"romance|romantic movies?",
        "comedy": r"comedy|comedies|funny movies?",
        "action": r"action movies?",
        "tragic": r"tragedy|tragic stories?|tragic movies?",
        "heartbreaking": r"heartbreak|heartbreaking",
        "gore": r"gore|gory",
        "love_triangles": r"love triangles?",
        "complicated_story": (
            r"complicated stories?|complicated relationships|"
            r"complex storylines?"
        ),
        "sad_ending": r"sad endings?|heartbreaking endings?",
    }

    for preference, pattern in avoid_patterns.items():

        if _is_negated_preference(message, pattern):
            if preference not in result["avoid"]:
                result["avoid"].append(preference)

    # Broad requests to avoid negative or upsetting content.
    broad_negative_content_patterns = (
        r"\bnothing\s+(?:bad|awful|terrible|upsetting|disturbing)\s+(?:ever\s+)?happens\b",
        r"\bno\s+(?:bad|awful|terrible|upsetting|disturbing)\s+(?:things|events)\s+(?:happen|occur)\b",
        r"\bwithout\s+(?:any\s+)?(?:bad|awful|terrible|upsetting|disturbing)\s+(?:things|events)\b",
    )

    if any(
        re.search(pattern, message, re.IGNORECASE)
        for pattern in broad_negative_content_patterns
    ):
        for preference in ("tragic", "heartbreaking", "violence"):
            if preference not in result["avoid"]:
                result["avoid"].append(preference)

    # LANGUAGE

    languages = {
        "English": r"\b(english|hollywood)\b",
        "Hindi": r"\b(hindi|bollywood)\b",
        "Tamil": r"\btamil\b",
        "Telugu": r"\btelugu\b",
        "Malayalam": r"\bmalayalam\b",
        "Kannada": r"\bkannada\b",
        "Korean": r"\bkorean\b",
        "Japanese": r"\bjapanese\b",
        "French": r"\bfrench\b",
        "Spanish": r"\bspanish\b",
        "Chinese": r"\b(chinese|mandarin)\b",
        "German": r"\bgerman\b",
        "Italian": r"\bitalian\b",
        "Russian": r"\brussian\b",
        "Portuguese": r"\bportuguese\b",
        "Bengali": r"\b(bengali|bangla)\b",
        "Marathi": r"\bmarathi\b",
        "Arabic": r"\barabic\b",
        "Turkish": r"\bturkish\b",
    }

    for language, pattern in languages.items():

        if re.search(pattern, message, re.IGNORECASE):
            if _is_negated_preference(message, pattern):
                continue

            result["language"] = language
            break

    # RELEASE YEAR

    year_matches = re.findall(
        r"\b(19\d{2}|20\d{2})\b",
        message,
    )

    has_year_boundary = re.search(
        r"\b(after|before|since|from|until|through|"
        r"earlier than|later than|older than|newer than|"
        r"between)\b",
        message,
    )

    if len(year_matches) == 1 and not has_year_boundary:
        result["release_year"] = int(year_matches[0])

    # DURATION PREFERENCE

    if re.search(
        r"\b(short movie|short film|quick watch)\b",
        message,
    ):
        result["duration_preference"] = "short"

    elif re.search(
        r"\b(long movie|long film)\b",
        message,
    ):
        result["duration_preference"] = "long"

    # EMOTIONAL DIRECTION

   
    # EMOTIONAL DIRECTION

    current = result["current_emotion"]
    desired = result["desired_emotions"]
    experiences = result["desired_experiences"]

    # Explicit requests to intensify an emotion
    if re.search(
        r"\b(cry more|feel worse|make me sadder|"
        r"intensify my feelings)\b",
        message,
    ):
        result["emotion_direction"] = "INTENSIFY"

    # Explicit requests for escapist entertainment
    elif re.search(
        r"\b(forget everything|forget a bad day|"
        r"forget about my bad day|forget my problems|"
        r"escape reality|distract me|take my mind off|"
        r"take my mind off my problems)\b",
        message,
    ):
        result["emotion_direction"] = "ESCAPE"

    # Explicit requests to maintain a positive mood
    elif current and re.search(
        r"\b(keep me happy|stay happy|same mood|"
        r"keep this feeling)\b",
        message,
    ):
        result["emotion_direction"] = "MAINTAIN"

    # Explicit mood transformation requests
    elif current and re.search(
        r"\b(feel better|cheer me up|lift my mood|"
        r"change my mood|improve my mood|"
        r"get out of this mood|turn my day around|"
        r"bad day|rough day|tough day|"
        r"kuch achha dikhao|kuch accha dikhao|"
        r"mood achha karo|mood fresh karo)\b",
        message,
    ):
        result["emotion_direction"] = "CHANGE"

    # Matching the current emotion with a desired emotion
    elif current and desired and current in desired:
        result["emotion_direction"] = "MATCH"

    # Different desired emotion means mood transformation
    elif current and desired and current not in desired:
        result["emotion_direction"] = "CHANGE"

    # A desired experience alone does not imply mood transformation
    elif desired or experiences:
        result["emotion_direction"] = "EXPLORE"


    # TARGET EMOTION

    if desired:
        result["target_emotion"] = desired[0]

    # A standalone emotion word can also be a movie title.
    # Ask for clarification rather than guessing.
    if re.fullmatch(r"[a-z][a-z'’-]*", message):
        possible_emotion = normalize_emotion(message)

        if possible_emotion in PRIMARY_EMOTIONS:
            result["movie_title_query"] = original_message if "original_message" in locals() else message
            result["clarification_needed"] = True
            result["clarification_question"] = (
                f"Do you mean the movie titled '{message}', "
                f"or movies that make you feel {message}?"
            )
            result["intent"] = "movie_search"
            result["confidence"] = 0.5
            return validate_extraction(result)

    # Explicit current-to-desired mood transformation phrases.
    # This supplements the general rule-based emotion detection.
    if re.search(r"\b(i feel|i am|i'm)\s+(sad|unhappy|down)\b", message):
        if "sadness" in PRIMARY_EMOTIONS and "sadness" not in result["current_emotions"]:
            result["current_emotions"].append("sadness")
        if result["current_emotions"]:
            result["current_emotion"] = result["current_emotions"][0]

    if re.search(
        r"\b(make me happy|feel happy|cheer me up|"
        r"something to make me happy|mood better)\b",
        message,
    ):
        _add_supported_emotion(result, "happiness")

    if re.search(r"\b(i feel|i am|i'm)\s+(sad|unhappy|down)\b", message) and (
        "happiness" in result["desired_emotions"]
        or "feel_good" in result["desired_experiences"]
    ):
        result["emotion_direction"] = "CHANGE"

    # Extract title from explicit movie-detail questions.
    detail_match = re.match(
        r"^\s*(?:tell me about|explain|plot of|story of|"
        r"who directed|cast of|actor in)\s+(.+?)\s*[?.!]*\s*$",
        original_message,
        re.IGNORECASE,
    )
    if detail_match:
        extracted_title = detail_match.group(1).strip(" \t.,!?\"'")
        if extracted_title:
            result["movie_title_query"] = extracted_title

    # INTENT CLASSIFICATION

    comparison_match = re.search(
        r"\b(?:compare|comparison of|difference between)\s+"
        r"(.+?)\s+"
        r"(?:and|with|versus|vs\.?|to)\s+"
        r"(.+?)\s*[?.!]*$",
        original_message,
        re.IGNORECASE,
    )

    if not comparison_match:
        comparison_match = re.search(
            r"^\s*(.+?)\s+(?:versus|vs\.?)\s+"
            r"(.+?)\s*[?.!]*$",
            original_message,
            re.IGNORECASE,
        )

    if comparison_match and re.search(
        r"\b(compare|comparison|difference between|versus|vs\.?)\b",
        message,
    ):
        result["movie_titles"] = clean_string_list([
            comparison_match.group(1).strip(),
            comparison_match.group(2).strip(),
        ])[:5]

    if re.search(
        r"\b(compare|comparison|difference between|versus|vs\.?)\b",
        message,
    ):
        result["intent"] = "movie_comparison"

    elif re.search(
        r"\b(tell me about|explain|plot of|story of|"
        r"who directed|cast of|actor in)\b",
        message,
    ):
        result["intent"] = "movie_details"

    elif (
        result["current_emotions"]
        and result["emotion_direction"] == "CHANGE"
    ):
        result["intent"] = "mood_transformation"

    elif (
        len(result["current_emotions"]) > 1
        or len(desired) > 1
    ):
        result["intent"] = "mixed_emotion_recommendation"

    elif (
        re.search(r"\b(recommend|suggest|show me|find me)\b", message)
        and (
            result["language"]
            or result["release_year"]
            or result["ending_preference"] != "any"
            or result["avoid"]
        )
    ):
        result["intent"] = "genre_based_recommendation"

    # Explicit genres take priority over inferred experiences.
    # Preserve story-based intent when story preferences are
    # the main request and no desired emotion/experience exists.
    elif result["genres"] and (
        not result["story_preferences"]
        or result["desired_experiences"]
        or desired
    ):
        result["intent"] = "genre_based_recommendation"

    elif (
        result["desired_experiences"]
        or desired
        or (
            "lighthearted" in result["story_preferences"]
            and re.search(
                r"\b(show|dikhao|batao|suggest|recommend|movie|film)\b",
                message,
            )
        )
    ):
        result["intent"] = "emotion_based_recommendation"

    elif result["story_preferences"]:
        result["intent"] = "story_based_recommendation"

    elif result["genres"]:
        result["intent"] = "genre_based_recommendation"

    elif re.search(
        r"\b(similar to|movies like|films like)\b",
        message,
    ):
        result["intent"] = "movie_search"

    elif re.search(
        r"\b(movie|movies|film|films|watch|"
        r"recommend|suggest|show me|find me)\b",
        message,
    ):
        result["intent"] = "movie_search"

    else:
        result["intent"] = "general_conversation"

    result["confidence"] = 0.65

    return validate_extraction(result)


# ============================================================
# 9. MAIN EMOTION EXTRACTION FUNCTION
# ============================================================

def _merge_explicit_local_constraints(
    gemini_result: Dict[str, Any],
    local_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Supplement Gemini output with explicit, locally detected constraints."""

    merged = dict(gemini_result)

    # Preserve explicit local recommendation intent when Gemini
    # incorrectly classifies a clear movie request as general conversation.
    recommendation_intents = {
        "genre_based_recommendation",
        "emotion_based_recommendation",
        "story_based_recommendation",
        "mixed_emotion_recommendation",
        "movie_search",
    }

    local_intent = local_result.get("intent")
    has_local_recommendation_signal = any([
        bool(local_result.get("genres")),
        bool(local_result.get("desired_emotions")),
        bool(local_result.get("desired_experiences")),
        bool(local_result.get("story_preferences")),
        bool(local_result.get("movie_title_query")),
        bool(local_result.get("movie_titles")),
    ])

    if (
        merged.get("intent") == "general_conversation"
        and local_intent in recommendation_intents
        and has_local_recommendation_signal
    ):
        merged["intent"] = local_intent

    # Merge explicit list constraints without removing Gemini values.
    for field in (
        "genres",
        "story_preferences",
        "avoid",
        "current_emotions",
        "desired_emotions",
        "desired_experiences",
    ):
        combined = (
            clean_string_list(merged.get(field))
            + clean_string_list(local_result.get(field))
        )
        merged[field] = clean_string_list(combined)

    # Explicitly detected language in the user message overrides Gemini.
    if local_result.get("language") not in (None, ""):
        merged["language"] = local_result["language"]

    # Fill missing scalar constraints without overwriting Gemini values.
    for field in (
        "release_year",
        "duration_preference",
        "target_emotion",
        "emotion_direction",
        "intensity",
    ):
        if (
            merged.get(field) in (None, "")
            and local_result.get(field) not in (None, "")
        ):
            merged[field] = local_result[field]

    # "any" is the default, not an explicit ending preference.
    if (
        merged.get("ending_preference") in (None, "", "any")
        and local_result.get("ending_preference") not in (None, "", "any")
    ):
        merged["ending_preference"] = local_result["ending_preference"]

    # Merge explicit content-safety preferences.
    gemini_safety = merged.get("content_safety")
    local_safety = local_result.get("content_safety")

    if not isinstance(gemini_safety, dict):
        gemini_safety = {}

    if not isinstance(local_safety, dict):
        local_safety = {}

    combined_exclusions = (
        clean_string_list(gemini_safety.get("exclude"))
        + clean_string_list(local_safety.get("exclude"))
    )

    merged["content_safety"] = {
        "strict": (
            parse_boolean(gemini_safety.get("strict")) is True
            or parse_boolean(local_safety.get("strict")) is True
        ),
        "exclude": clean_string_list(combined_exclusions),
    }

    return validate_extraction(merged)


def extract_emotion_and_intent(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Use Gemini for broad natural-language understanding.
    Fall back to deterministic local extraction on any failure.
    """

    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("User message cannot be empty.")

    user_message = user_message.strip()
    started = time.perf_counter()

    # FAST PATH: clearly social conversation does not need
    # a separate Gemini intent-extraction request.
    simple_conversation_patterns = (
        # Greetings and chat openings
        r"hi[!.]?",
        r"hello[!.]?",
        r"hey[!.]?",
        r"hi there[!.]?",
        r"hello there[!.]?",
        r"hey there[!.]?",
        r"good morning[!.]?",
        r"good afternoon[!.]?",
        r"good evening[!.]?",
        r"good night[!.]?",
        r"morning[!.]?",
        r"afternoon[!.]?",
        r"evening[!.]?",
        r"how are you[?.!]?",
        r"how are you doing[?.!]?",
        r"how's it going[?.!]?",
        r"what's up[?.!]?",
        r"whats up[?.!]?",
        r"how have you been[?.!]?",
        r"nice to meet you[!.]?",

        # Thanks and polite refusals
        r"thank you[!.]?",
        r"thanks[!.]?",
        r"thanks a lot[!.]?",
        r"thank you so much[!.]?",
        r"many thanks[!.]?",
        r"no thank you[!.]?",
        r"no thanks[!.]?",
        r"no[,.!\\s]+thank you[.!]?",
        r"no[,.!\\s]+thanks[.!]?",
        r"not now[.!]?",
        r"you are welcome[!.]?",
        r"you're welcome[!.]?",
        r"welcome[!.]?",
        r"my pleasure[!.]?",
        r"please[!.]?",
        r"sorry[!.]?",
        r"i am sorry[!.]?",
        r"i'm sorry[!.]?",

        # Acknowledgements
        r"ok[!.]?",
        r"okay[!.]?",
        r"alright[!.]?",
        r"all right[!.]?",
        r"got it[!.]?",
        r"understood[!.]?",
        r"sure[!.]?",
        r"perfect[!.]?",
        r"great[!.]?",
        r"awesome[!.]?",
        r"cool[!.]?",
        r"sounds good[!.]?",
        r"that's fine[!.]?",
        r"thats fine[!.]?",
        r"no problem[!.]?",
        r"fine[!.]?",
        r"yes[!.]?",
        r"yeah[!.]?",
        r"yep[!.]?",
        r"no[!.]?",
        r"nope[!.]?",

        # Conversation closings
        r"bye[!.]?",
        r"goodbye[!.]?",
        r"bye bye[!.]?",
        r"see you[!.]?",
        r"see you later[!.]?",
        r"talk to you later[!.]?",
        r"catch you later[!.]?",
        r"take care[!.]?",
        r"have a nice day[!.]?",
        r"have a good day[!.]?",
        r"have a good evening[!.]?",
        r"have a good night[!.]?",
        r"until next time[!.]?",
        r"that's all[!.]?",
        r"thats all[!.]?",
        r"nothing else[!.]?",

        # Casual conversation
        r"tell me a joke",
        r"how is your day[?.!]?",
        r"how's your day[?.!]?",
        r"what can you do[?.!]?",
    )

    is_simple_conversation = any(
        re.fullmatch(pattern, user_message, re.IGNORECASE)
        for pattern in simple_conversation_patterns
    )

    has_pending_clarification = (
        isinstance(conversation_context, dict)
        and bool(conversation_context.get("pending_clarification"))
    )

    if is_simple_conversation and not has_pending_clarification:
        result = extract_emotion_locally(
            user_message=user_message,
            conversation_context=conversation_context,
        )

        if result.get("intent") == "general_conversation":
            logger.info(
                "PERF local_conversation_fast_path_ms=%.2f",
                (time.perf_counter() - started) * 1000,
            )
            return result

    # FAST PATH: explicit, independent movie-filter requests.
    # Keep Gemini for ambiguous requests and conversational follow-ups.
    follow_up_patterns = (
        r"\b(more|another|those|them|these|same|similar|"
        r"like these|like that|instead|also|continue|again)\b",
    )

    is_follow_up = any(
        re.search(pattern, user_message, re.IGNORECASE)
        for pattern in follow_up_patterns
    )

    is_explicit_recommendation = bool(
        re.search(
            r"\b(recommend|suggest|show me|find me)\b",
            user_message,
            re.IGNORECASE,
        )
    )

    if (
        not has_pending_clarification
        and not is_follow_up
        and is_explicit_recommendation
    ):
        local_result = extract_emotion_locally(
            user_message=user_message,
            conversation_context=conversation_context,
        )

        explicit_filter_count = sum([
            bool(local_result.get("genres")),
            bool(local_result.get("language")),
            bool(local_result.get("release_year")),
            local_result.get("ending_preference") not in (None, "any"),
            bool(local_result.get("avoid")),
        ])

        has_explicit_filters = explicit_filter_count >= 2

        if (
            local_result.get("intent")
            in {
                "genre_based_recommendation",
                "emotion_based_recommendation",
                "story_based_recommendation",
            }
            and has_explicit_filters
        ):
            logger.info(
                "PERF local_recommendation_fast_path_ms=%.2f",
                (time.perf_counter() - started) * 1000,
            )
            return local_result

    try:
        prompt = build_extraction_prompt(
            user_message=user_message,
            conversation_context=conversation_context,
        )

        response = generate_response(prompt)
        parsed_data = parse_gemini_json(response)

        if not isinstance(parsed_data, dict) or not parsed_data:
            raise ValueError("Gemini returned invalid extraction data.")

        gemini_result = validate_extraction(parsed_data)

        local_result = extract_emotion_locally(
            user_message=user_message,
            conversation_context=conversation_context,
        )

        result = _merge_explicit_local_constraints(
            gemini_result,
            local_result,
        )

        logger.info(
            "PERF gemini_extraction_ms=%.2f confidence=%.2f",
            (time.perf_counter() - started) * 1000,
            result.get("confidence", 0.0),
        )

        return result

    except Exception:
        logger.exception(
            "Gemini extraction failed. Using local extraction fallback."
        )

        result = extract_emotion_locally(
            user_message=user_message,
            conversation_context=conversation_context,
        )

        logger.info(
            "PERF local_fallback_ms=%.2f",
            (time.perf_counter() - started) * 1000,
        )

        return result


# 10. SIMPLE ALIAS
# ============================================================

def extract_user_intent(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Alternative function name for chatbot integration."""

    return extract_emotion_and_intent(
        user_message=user_message,
        conversation_context=conversation_context,
    )


# ============================================================
# 11. LOCAL FALLBACK TEST
# ============================================================

if __name__ == "__main__":

    test_messages = [
        "I had a bad day. Suggest something funny.",
        "I want a cute romantic movie.",
        "I feel sad and want something comforting.",
        "I'm feeling anxious.",
        "I'm overwhelmed.",
        "I'm bored.",
        "I'm sad but want something cheerful.",
        "I want a sad movie.",
        "I'm sad and want to cry more.",
        "Suggest something relaxing.",
        "I want a wholesome movie.",
        "I want an intense thriller.",
        "I need a movie that motivates me.",
        "I want something that keeps me guessing.",
        "Suggest a scary horror movie.",
        "Find an English comedy released in 2020.",
        "I want a romantic movie with a happy ending.",
        "I want a movie without violence or horror.",
        "I don't want horror movies.",
        "I want a psychological thriller.",
        "I want a movie without romance.",
        "I'm anxious and mentally exhausted. Suggest something relaxing.",
        "I want a realistic romantic story with emotional depth.",
        "I want a movie without a sad ending.",
        "I want a thriller but no horror or violence.",
        "I want something lighthearted, not complicated.",
        "I want a movie with strong chemistry and a happy ending.",
        "I want a movie that makes me feel hopeful.",
    ]

    print("\n========== FEELFLIX LOCAL EMOTION TEST ==========\n")

    for message in test_messages:

        print("USER:", message)

        result = extract_emotion_locally(message)

        print("INTENT:", result["intent"])
        print("CURRENT EMOTION:", result["current_emotion"])
        print("CURRENT EMOTIONS:", result["current_emotions"])
        print("DESIRED EMOTIONS:", result["desired_emotions"])
        print("DESIRED EXPERIENCES:", result["desired_experiences"])
        print("EMOTION DIRECTION:", result["emotion_direction"])
        print("INTENSITY:", result["intensity"])
        print("GENRES:", result["genres"])
        print("STORY PREFERENCES:", result["story_preferences"])
        print("LANGUAGE:", result["language"])
        print("RELEASE YEAR:", result["release_year"])
        print("ENDING:", result["ending_preference"])
        print("AVOID:", result["avoid"])
        print("-" * 70)
