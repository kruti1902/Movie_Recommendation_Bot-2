
import json
import re
import logging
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


# ============================================================
# 1. DEFAULT EXTRACTION RESULT
# ============================================================

def get_default_extraction() -> Dict[str, Any]:
    """Return a consistent default extraction structure."""

    return {
        "intent": "general_conversation",
        "current_emotion": None,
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
        "movie_title_query": None,
        "confidence": 0.0,
        "clarification_needed": False,
        "clarification_question": None,
    }


# ============================================================
# 2. GEMINI EXTRACTION PROMPT
# ============================================================

def build_extraction_prompt(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a comprehensive movie and emotion extraction prompt."""

    taxonomy = get_taxonomy_summary()
    context = conversation_context or {}

    prompt = f"""
You are the intelligence engine of FeelFlix,
a conversational and emotion-aware movie recommendation system.

Understand natural-language movie requests, including
complex preferences, indirect expressions and follow-ups.

Extract what the user actually means.
Never invent preferences or movie facts.

IMPORTANT EMOTION DISTINCTIONS:

- current_emotion: What the user currently feels.
- desired_emotions: What the user wants to feel from a movie.
- desired_experiences: The emotional experience wanted from a movie.
- target_emotion: The main emotional destination.
- emotion_direction: How the desired experience relates
  to the user's current emotion.

Examples:

"I am sad but want something cheerful."
current_emotion = sadness
desired_emotions = [happiness]
desired_experiences = [feel_good]
emotion_direction = CHANGE

"I want a movie that makes me cry."
desired_emotions = [sadness]
desired_experiences = [tearjerker]
emotion_direction = EXPLORE

"I am sad and want to cry more."
current_emotion = sadness
desired_emotions = [sadness]
desired_experiences = [tearjerker]
emotion_direction = INTENSIFY

"I want a cute love story."
genres = [Romance]
desired_emotions = [love]
desired_experiences = [cute_romance]

"I need a movie that motivates me."
Extract supported motivational, inspiring or empowering
experience values from the taxonomy.

"I want an intense thriller."
genres = [Thriller]
Extract suspenseful or emotionally intense experiences
when supported by the taxonomy.
intensity = 4

"I want something that keeps me guessing."
Extract mysterious or suspenseful experiences when supported.

NEGATIVE PREFERENCES:

"I don't want horror."
avoid = [horror]
genres must NOT include Horror.

"I want a movie without violence or horror."
avoid = [violence, horror]
genres must NOT include Horror.

"I don't want a sad ending."
Extract the appropriate supported ending or avoidance preference.

GENERAL MOVIE INTENTS:

Recognize:
- Movie recommendations.
- Genre-based searches.
- Specific movie titles.
- Movie information and explanations.
- Similar movies.
- Movie comparisons.
- Story, plot and theme preferences.
- Actors, directors and cast questions.
- Underrated and popular movies.
- Language and country preferences.
- Release year and decade.
- Runtime and rating.
- Ending preferences.
- Streaming preferences.
- Multiple combined conditions.

Do not classify every request as emotion-based.

NATURAL LANGUAGE:

Understand synonyms, paraphrases, informal expressions,
misspellings and indirect requests.

Examples:
"Something gripping" = suspenseful.
"Keep me on my toes" = suspense.
"Something that blows my mind" = mind-bending.
"Lift my spirits" = uplifting or feel-good.
"I need a good laugh" = comedy or feel-good.
"Something that touches my heart" = heartwarming.
"Something fast-paced" = fast pacing.
"Something underrated" = underrated discovery.

INTENSITY:

1 = Very light or mild.
2 = Low intensity.
3 = Moderate or balanced.
4 = High intensity.
5 = Extremely intense.

Return null if intensity is not specified or reasonably implied.

FILTERS:

Extract all explicitly mentioned:
- Genres.
- Language.
- Release year.
- Runtime or duration.
- Rating.
- Ending preference.
- Story preferences.
- Experiences to avoid.
- Movie title.
- Other relevant preferences.

The release_year field represents a single year.
Do not invent a year from a range.

CONVERSATION CONTEXT:

Use previous context to understand follow-up messages.
Retain previous preferences unless the user changes them.

SUPPORTED TAXONOMY:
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

USER MESSAGE:
{user_message}

RETURN JSON ONLY:

{{
    "intent": "emotion_based_recommendation",
    "current_emotion": null,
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
    "movie_title_query": null,
    "confidence": 0.0,
    "clarification_needed": false,
    "clarification_question": null
}}

FINAL RULES:
1. Extract all applicable preferences.
2. Keep current and desired emotions separate.
3. Never invent movie facts or metadata.
4. Use only supported taxonomy values for emotions and experiences.
5. Do not treat rejected genres as requested genres.
6. Preserve movie titles when identified.
7. Use null for unknown single values.
8. Use empty lists for unknown list values.
9. Return valid JSON only.
"""

    return prompt


# ============================================================
# 3. EXTRACT JSON FROM GEMINI RESPONSE
# ============================================================

def parse_gemini_json(response: str) -> Dict[str, Any]:
    """Convert Gemini text into a Python dictionary."""

    if not response:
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
        match = re.search(
            r"\{.*\}",
            cleaned_response,
            flags=re.DOTALL,
        )

        if not match:
            raise ValueError(
                "Could not find valid JSON in Gemini response."
            )

        result = json.loads(match.group())

    if not isinstance(result, dict):
        raise ValueError("Gemini response must be a JSON object.")

    return result


# ============================================================
# 4. VALIDATION HELPERS
# ============================================================

def clean_string_list(value: Any) -> List[str]:
    """Convert a value into a clean list of strings."""

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    return [
        item.strip()
        for item in value
        if isinstance(item, str) and item.strip()
    ]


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
    """Add the first supported experience from candidate aliases."""

    for candidate in candidates:
        normalized = normalize_experience(candidate)

        if (
            normalized in EMOTIONAL_EXPERIENCES
            and normalized not in result["desired_experiences"]
        ):
            result["desired_experiences"].append(normalized)
            return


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


def _is_negated_preference(
    message: str,
    preference_pattern: str,
) -> bool:
    """
    Detect whether a preference is explicitly rejected.

    Handles expressions such as:
    - no horror
    - without horror
    - avoid horror
    - no violence or horror
    - I don't want horror
    """

    negative_pattern = (
        r"\b(?:no|not|without|avoid|exclude|"
        r"don't want|do not want|not interested in)\b"
        r"[^.!?]{0,45}\b(?:"
        + preference_pattern
        + r")\b"
    )

    return bool(re.search(negative_pattern, message))


# ============================================================
# 5. NORMALIZE AND VALIDATE EXTRACTION RESULT
# ============================================================

def validate_extraction(
    extracted_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate extraction and return a consistent structure."""

    result = get_default_extraction()

    if not isinstance(extracted_data, dict):
        return result

    result.update(extracted_data)

    # Intent
    if result.get("intent") not in USER_INTENTS:
        result["intent"] = "general_conversation"

    # Current emotion
    current_emotion = result.get("current_emotion")

    if current_emotion:
        current_emotion = normalize_emotion(current_emotion)

        if current_emotion in PRIMARY_EMOTIONS:
            result["current_emotion"] = current_emotion
        else:
            result["current_emotion"] = None

    # Desired emotions and experiences
    result["desired_emotions"] = validate_emotions(
        result.get("desired_emotions")
    )

    result["desired_experiences"] = validate_experiences(
        result.get("desired_experiences")
    )

    # Target emotion
    target_emotion = result.get("target_emotion")

    if target_emotion:
        target_emotion = normalize_emotion(target_emotion)

        if target_emotion in PRIMARY_EMOTIONS:
            result["target_emotion"] = target_emotion
        else:
            result["target_emotion"] = None

    # Direction
    direction = result.get("emotion_direction")

    if isinstance(direction, str):
        direction = direction.strip().upper()

    if direction not in EMOTION_DIRECTIONS:
        result["emotion_direction"] = None
    else:
        result["emotion_direction"] = direction

    # Intensity
    intensity = result.get("intensity")

    try:
        intensity = int(intensity)

        if 1 <= intensity <= 5:
            result["intensity"] = intensity
        else:
            result["intensity"] = None

    except (TypeError, ValueError):
        result["intensity"] = None

    # Ending
    ending = result.get("ending_preference")

    if ending not in ENDING_PREFERENCES:
        result["ending_preference"] = "any"

    # Lists
    result["genres"] = clean_string_list(
        result.get("genres")
    )

    result["story_preferences"] = clean_string_list(
        result.get("story_preferences")
    )

    result["avoid"] = clean_string_list(
        result.get("avoid")
    )

    # Confidence
    try:
        confidence = float(result.get("confidence", 0))

        result["confidence"] = max(
            0.0,
            min(1.0, confidence),
        )

    except (TypeError, ValueError):
        result["confidence"] = 0.0

    # Clarification
    result["clarification_needed"] = bool(
        result.get("clarification_needed", False)
    )

    question = result.get("clarification_question")

    if not isinstance(question, str) or not question.strip():
        result["clarification_question"] = None

    # Movie title
    movie_title = result.get("movie_title_query")

    if not isinstance(movie_title, str) or not movie_title.strip():
        result["movie_title_query"] = None

    # Language
    language = result.get("language")

    if not isinstance(language, str) or not language.strip():
        result["language"] = None

    # Release year
    release_year = result.get("release_year")

    try:
        year = int(release_year)

        if 1888 <= year <= 2100:
            result["release_year"] = year
        else:
            result["release_year"] = None

    except (TypeError, ValueError):
        result["release_year"] = None

    # Duration preference
    duration = result.get("duration_preference")

    if duration is not None and not isinstance(duration, str):
        result["duration_preference"] = None

    return result


# ============================================================
# 6. LOCAL RULE-BASED FALLBACK
# ============================================================

def extract_emotion_locally(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Local fallback for movie preferences.

    Gemini remains the primary extraction engine.
    """

    message = user_message.lower().strip()
    result = get_default_extraction()

    # --------------------------------------------------------
    # CURRENT EMOTION
    # --------------------------------------------------------

    current_patterns = {
        "sadness": (
            r"\b(sad|unhappy|down|upset|depressed|low|"
            r"bad day|rough day|feeling blue)\b"
        ),
        "happiness": r"\b(happy|happier|joyful|cheerful|excited)\b",
        "anger": r"\b(angry|furious|mad|irritated)\b",
        "loneliness": r"\b(lonely|alone|isolated)\b",
        "heartbreak": r"\b(heartbroken|heartbreak)\b",
        "fear": r"\b(scared|afraid|frightened|terrified)\b",
        "anxiety": r"\b(anxious|nervous|worried|uneasy)\b",
        "stress": r"\b(stressed|overwhelmed|under pressure)\b",
        "boredom": r"\b(bored|uninterested)\b",
        "confusion": r"\b(confused|uncertain)\b",
        "frustration": r"\b(frustrated|annoyed)\b",
        "curiosity": r"\b(curious|intrigued)\b",
        "hope": r"\b(hopeful|optimistic)\b",
        "confidence": r"\b(confident|self-assured)\b",
        "guilt": r"\b(guilty|regretful)\b",
        "jealousy": r"\b(jealous|envious)\b",
        "surprise": r"\b(surprised|astonished)\b",
        "disgust": r"\b(disgusted|repulsed)\b",
    }

    current_context = re.search(
        r"\b(i feel|i am|i'm|i have been feeling|"
        r"i've been feeling|feeling|i had|having)\b",
        message,
    )

    if current_context:
        for emotion, pattern in current_patterns.items():

            if re.search(pattern, message):
                normalized = normalize_emotion(emotion)

                if normalized in PRIMARY_EMOTIONS:
                    result["current_emotion"] = normalized
                    break

    # --------------------------------------------------------
    # DESIRED EXPERIENCES
    # --------------------------------------------------------

    experience_rules = [
        (
            r"\b(cry|makes me cry|tearjerker|heartbreaking|"
            r"emotionally devastating|sad movie|something sad)\b",
            ("tearjerker",),
        ),
        (
            r"\b(cute|sweet|adorable|innocent)\b.*"
            r"\b(romance|romantic|love|relationship)\b|"
            r"\b(cute romance|cute romantic)\b",
            ("cute_romance",),
        ),
        (
            r"\b(comfort|comforting|cozy|warm|safe feeling)\b",
            ("comforting",),
        ),
        (
            r"\b(healing|help me heal|recover emotionally)\b",
            ("healing",),
        ),
        (
            r"\b(feel[- ]?good|uplifting|cheerful|"
            r"make me laugh|good laugh|lift my spirits)\b",
            ("feel_good",),
        ),
        (
            r"\b(relax|relaxing|calm|peaceful|unwind|soothing)\b",
            ("relaxing",),
        ),
        (
            r"\b(escape reality|forget everything|"
            r"distract me|take my mind off)\b",
            ("escapist",),
        ),
        (
            r"\b(inspir\w*|motivat\w*|encourag\w*|"
            r"life lessons|never give up|overcome challenges)\b",
            ("inspiring", "motivational", "empowering"),
        ),
        (
            r"\b(suspense|edge of my seat|edge-of-seat|"
            r"gripping|keep me guessing|on my toes|"
            r"intense thriller|highly suspenseful)\b",
            ("suspenseful", "emotionally_intense"),
        ),
        (
            r"\b(mysterious|mystery|unpredictable|"
            r"plot twists|keeps me guessing)\b",
            ("mysterious",),
        ),
        (
            r"\b(mind[- ]?bending|mind blowing|"
            r"twisted storyline|complex twist)\b",
            ("mind_bending",),
        ),
        (
            r"\b(scary|terrifying|frightening|"
            r"extremely scary|horrifying)\b",
            ("emotionally_intense",),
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
            r"\b(playful|lighthearted|light-hearted)\b",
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
            r"\b(emotionally intense|intense emotional)\b",
            ("emotionally_intense",),
        ),
        (
            r"\b(psychological thriller)\b",
            ("psychological_thriller",),
        ),
    ]

    for pattern, candidates in experience_rules:
        if re.search(pattern, message):
            _add_supported_experience(result, *candidates)

    # --------------------------------------------------------
    # DESIRED EMOTIONS
    # --------------------------------------------------------

    experience_emotions = {
        "tearjerker": "sadness",
        "cute_romance": "love",
        "feel_good": "happiness",
        "comforting": "peace",
        "healing": "peace",
        "relaxing": "peace",
        "empowering": "confidence",
    }

    for experience in result["desired_experiences"]:
        emotion = experience_emotions.get(experience)

        if emotion:
            _add_supported_emotion(result, emotion)

    # --------------------------------------------------------
    # GENRES
    # --------------------------------------------------------

    genre_patterns = {
        "Action": r"\b(action|action-packed)\b",
        "Adventure": r"\b(adventure|adventurous)\b",
        "Animation": r"\b(animation|animated)\b",
        "Comedy": r"\b(comedy|funny|humorous)\b",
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

        if re.search(pattern, message, re.IGNORECASE):

            # Exclude a genre when the user explicitly rejects it.
            if genre == "Horror" and _is_negated_preference(
                message,
                r"horror|scary movies?|frightening movies?",
            ):
                continue

            if genre == "Romance" and _is_negated_preference(
                message,
                r"romance|romantic movies?",
            ):
                continue

            if genre == "Comedy" and _is_negated_preference(
                message,
                r"comedy|funny movies?",
            ):
                continue

            if genre not in result["genres"]:
                result["genres"].append(genre)

    # --------------------------------------------------------
    # INTENSITY
    # --------------------------------------------------------

    intensity_patterns = [
        (
            5,
            r"\b(extremely intense|extremely scary|terrifying|"
            r"edge of my seat|absolutely gripping)\b",
        ),
        (
            4,
            r"\b(very intense|high intensity|really scary|"
            r"gripping|intense thriller|highly suspenseful|"
            r"scary horror|scary movie)\b",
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
            r"\b(very light|mildly emotional|"
            r"not intense|easygoing)\b",
        ),
    ]

    for intensity, pattern in intensity_patterns:
        if re.search(pattern, message):
            result["intensity"] = intensity
            break

    # --------------------------------------------------------
    # ENDING PREFERENCES
    # --------------------------------------------------------

    if re.search(
        r"\b(happy ending|good ending|positive ending)\b",
        message,
    ):
        result["ending_preference"] = "happy"

    elif re.search(
        r"\b(sad ending|tragic ending|heartbreaking ending)\b",
        message,
    ):
        result["ending_preference"] = "sad"

    elif re.search(r"\b(bittersweet ending)\b", message):
        result["ending_preference"] = "bittersweet"

    elif re.search(r"\b(open ending|ambiguous ending)\b", message):
        result["ending_preference"] = "open"

    # --------------------------------------------------------
    # AVOID PREFERENCES
    # --------------------------------------------------------

    avoid_patterns = {
        "sadness": r"sad movies?|sadness|depressing",
        "violence": r"violence|violent",
        "horror": r"horror|scary movies?|frightening movies?",
        "romance": r"romance|romantic movies?",
        "tragic": r"tragedy|tragic|depressing",
        "heartbreaking": r"heartbreak|heartbreaking",
        "gore": r"gore|gory",
    }

    for preference, pattern in avoid_patterns.items():
        if _is_negated_preference(message, pattern):
            if preference not in result["avoid"]:
                result["avoid"].append(preference)

    # --------------------------------------------------------
    # LANGUAGE
    # --------------------------------------------------------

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
        "Chinese": r"\bchinese\b",
    }

    for language, pattern in languages.items():
        if re.search(pattern, message):
            result["language"] = language
            break

    # --------------------------------------------------------
    # RELEASE YEAR
    # --------------------------------------------------------

    year_match = re.search(
        r"\b(19\d{2}|20\d{2})\b",
        message,
    )

    if year_match:
        result["release_year"] = int(year_match.group(1))

    # --------------------------------------------------------
    # DURATION
    # --------------------------------------------------------

    if re.search(
        r"\b(short movie|under 90 minutes|less than 90 minutes)\b",
        message,
    ):
        result["duration_preference"] = "short"

    elif re.search(
        r"\b(long movie|over 150 minutes|more than 150 minutes)\b",
        message,
    ):
        result["duration_preference"] = "long"

    # --------------------------------------------------------
    # EMOTIONAL DIRECTION
    # --------------------------------------------------------

    current = result["current_emotion"]
    desired = result["desired_emotions"]
    experiences = result["desired_experiences"]

    if re.search(
        r"\b(cry more|feel worse|make me sadder|"
        r"intensify my feelings)\b",
        message,
    ):
        result["emotion_direction"] = "INTENSIFY"

    elif re.search(
        r"\b(forget everything|escape reality|"
        r"distract me|take my mind off)\b",
        message,
    ):
        result["emotion_direction"] = "ESCAPE"

    elif current and (desired or experiences):
        if current in desired:
            result["emotion_direction"] = "MATCH"
        else:
            result["emotion_direction"] = "CHANGE"

    elif desired or experiences:
        result["emotion_direction"] = "EXPLORE"

    elif current and re.search(
        r"\b(keep me happy|stay happy|same mood)\b",
        message,
    ):
        result["emotion_direction"] = "MAINTAIN"

    # --------------------------------------------------------
    # TARGET EMOTION
    # --------------------------------------------------------

    if desired:
        result["target_emotion"] = desired[0]

    # --------------------------------------------------------
    # INTENT CLASSIFICATION
    # --------------------------------------------------------

    movie_request = bool(
        re.search(
            r"\b(movie|movies|film|films|watch|recommend|"
            r"suggest|show me|find me|looking for)\b",
            message,
        )
    )

    if result["desired_experiences"] or result["desired_emotions"]:

        if current and result["emotion_direction"] in [
            "CHANGE",
            "INTENSIFY",
        ]:
            result["intent"] = "mood_transformation"
        else:
            result["intent"] = "emotion_based_recommendation"

    elif result["genres"]:
        result["intent"] = "genre_based_recommendation"

    elif movie_request:
        result["intent"] = "emotion_based_recommendation"

    else:
        result["intent"] = "general_conversation"

    result["confidence"] = 0.65

    return validate_extraction(result)


# ============================================================
# 7. MAIN EMOTION EXTRACTION FUNCTION
# ============================================================

def extract_emotion_and_intent(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Main extraction function.

    Gemini is the primary extraction engine.
    Local extraction is used when Gemini fails.
    """

    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("User message cannot be empty.")

    prompt = build_extraction_prompt(
        user_message=user_message.strip(),
        conversation_context=conversation_context,
    )

    try:
        gemini_response = generate_response(prompt)

        extracted_data = parse_gemini_json(gemini_response)

        return validate_extraction(extracted_data)

    except Exception as error:

        logger.warning(
            "Gemini emotion extraction failed. "
            "Using local extraction fallback. Error: %s",
            error,
        )

        return extract_emotion_locally(
            user_message=user_message.strip(),
            conversation_context=conversation_context,
        )


# ============================================================
# 8. SIMPLE ALIAS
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
# 9. LOCAL FALLBACK TEST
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
    ]

    print("\n========== FEELFLIX LOCAL EMOTION TEST ==========\n")

    for message in test_messages:

        print("USER:", message)

        result = extract_emotion_locally(message)

        print("INTENT:", result["intent"])
        print("CURRENT EMOTION:", result["current_emotion"])
        print("DESIRED EMOTIONS:", result["desired_emotions"])
        print("DESIRED EXPERIENCES:", result["desired_experiences"])
        print("EMOTION DIRECTION:", result["emotion_direction"])
        print("INTENSITY:", result["intensity"])
        print("GENRES:", result["genres"])
        print("LANGUAGE:", result["language"])
        print("RELEASE YEAR:", result["release_year"])
        print("ENDING:", result["ending_preference"])
        print("AVOID:", result["avoid"])

        print("-" * 60)
