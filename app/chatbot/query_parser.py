
"""
FeelFlix - Hybrid Query Parser

Understands natural-language movie requests using:
1. Gemini extraction
2. Deterministic Python extraction
3. Conversation context
4. Emotion classification
5. Mood strategy
6. Emotion-to-movie mapping
"""

from typing import Any, Dict, List, Optional
import re
import logging

from app.emotion.emotion_extractor import (
    extract_emotion_and_intent,
    _is_negated_preference,
)
from app.emotion.emotion_classifier import classify_emotion_request
from app.emotion.mood_strategy import build_mood_strategy
from app.emotion.emotion_mapper import map_user_preferences
from app.emotion.emotion_taxonomy import (
    PRIMARY_EMOTIONS,
    EMOTIONAL_EXPERIENCES,
)

logger = logging.getLogger(__name__)


# ============================================================
# 1. DEFAULT QUERY STRUCTURE
# ============================================================

def get_default_query() -> Dict[str, Any]:
    """Return the default structured movie query."""

    return {
        "intent": "general_conversation",
        "request_type": "general",
        "current_emotion": None,
        "current_emotions": [],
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
        "content_safety": {"strict": False, "exclude": []},
        "movie_title_query": None,
        "movie_titles": [],
        "needs_clarification": False,
        "clarification_question": None,
        "emotion_mapping": {},
        "mood_strategy": {},
        "raw_extraction": {},
        "latest_extraction": {},
        "classification": {},
    }


# ============================================================
# 2. COMMON HELPERS
# ============================================================

def clean_list(value: Any) -> List[str]:
    """Convert strings and collections into unique clean strings."""

    if value is None:
        return []

    if isinstance(value, str):
        values = re.split(r"[,|]", value)

    elif isinstance(value, (list, tuple, set)):
        values = []

        for item in value:
            if isinstance(item, str):
                values.extend(re.split(r"[,|]", item))

    else:
        return []

    result = []
    seen = set()

    for item in values:
        item = item.strip()

        if item and item.lower() not in seen:
            result.append(item)
            seen.add(item.lower())

    return result


def has_value(value: Any) -> bool:
    """Check whether a value contains useful information."""

    if value is None:
        return False

    if isinstance(value, str):
        return bool(value.strip())

    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)

    return True


def normalize_boolean(value: Any) -> Optional[bool]:
    """Normalize common boolean representations."""

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"true", "yes", "1", "y"}:
            return True

        if normalized in {"false", "no", "0", "n"}:
            return False

    return None


def merge_unique(*collections: List[str]) -> List[str]:
    """Merge lists while preserving order and removing duplicates."""

    result = []
    seen = set()

    for collection in collections:
        for item in clean_list(collection):
            key = item.lower()

            if key not in seen:
                result.append(item)
                seen.add(key)

    return result


# ============================================================
# 2.1 LANGUAGE DETECTION
# ============================================================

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
        "Chinese": r"\bchinese\b|\bmandarin\b",
        "German": r"\bgerman\b",
        "Italian": r"\bitalian\b",
        "Russian": r"\brussian\b",
        "Portuguese": r"\bportuguese\b",
        "Bengali": r"\bbengali\b|\bbangla\b",
        "Marathi": r"\bmarathi\b",
        "Arabic": r"\barabic\b",
        "Turkish": r"\bturkish\b",
    }

    message = user_message.lower()

    for language, pattern in patterns.items():
        if re.search(pattern, message):
            return language

    return None


# ============================================================
# 2.2 CURRENT EMOTION DETECTION
# ============================================================

def detect_current_emotions(user_message: str) -> List[str]:
    """
    Detect emotions explicitly experienced by the user.

    A request for a sad or happy movie does not automatically
    mean that the user personally feels sad or happy.
    """

    if not isinstance(user_message, str):
        return []

    message = user_message.lower()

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
            r"\bi'm feeling happy\b",
            r"\bmain khush hoon\b",
            r"\bmujhe khushi ho rahi hai\b",
            r"\bmera mood achha hai\b",
            r"\bmann khush hai\b",
        ],
        "anger": [
            r"\bi feel angry\b",
            r"\bi am angry\b",
            r"\bi'm angry\b",
            r"\bi'm feeling angry\b",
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
            r"\bi'm feeling overwhelmed\b",
            r"\bi had a bad day\b",
            r"\bmujhe tension hai\b",
            r"\bmain pareshan hoon\b",
            r"\bbahut pressure hai\b",
            r"\bmain thak gaya hoon\b",
            r"\bmain thak gayi hoon\b",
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
            r"\bmain akela hoon\b",
            r"\bmain akeli hoon\b",
            r"\bmujhe akela lag raha hai\b",
            r"\bmain tanha hoon\b",
        ],
        "heartbreak": [
            r"\bi am heartbroken\b",
            r"\bi'm heartbroken\b",
            r"\bmy heart is broken\b",
            r"\bdil toot gaya\b",
            r"\bdil tut gaya\b",
            r"\bmera dil toot gaya\b",
            r"\bmera breakup hua hai\b",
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

    detected = []

    for emotion, expressions in patterns.items():
        if any(re.search(p, message) for p in expressions):
            detected.append(emotion)

    return detected


def detect_current_emotion(user_message: str) -> Optional[str]:
    """Return the first explicitly detected current emotion."""

    emotions = detect_current_emotions(user_message)

    return emotions[0] if emotions else None


# ============================================================
# 2.3 DESIRED EXPERIENCE DETECTION
# ============================================================

def detect_desired_experiences(user_message: str) -> List[str]:
    """
    Detect the movie experience the user wants.

    Only experiences present in the actual taxonomy are returned.
    """

    if not isinstance(user_message, str):
        return []

    message = user_message.lower()

    patterns = {
        "tearjerker": [
            r"\bi want to cry\b",
            r"\bmake me cry\b",
            r"\bmovies? that make me cry\b",
            r"\bi need a good cry\b",
            r"\bemotional\s+(?:(?:hindi|english|tamil|telugu|malayalam|bengali|marathi|french|spanish|german|japanese|korean|chinese)\s+)?(?:movies?|films?)\b",
            r"\bemotional films?\b",
            r"\bsomething emotional\b",
            r"\bvery emotional movies?\b",
            r"\bheart[- ]?touching movies?\b",
            r"\brula dene wali\b",
            r"\brula de\b",
            r"\baisi movie.*?rona\b",
            r"\bcry karna hai\b",
        ],
        "feel_good": [
            r"\bfeel[- ]?good\b",
            r"\bsomething cheerful\b",
            r"\bsomething uplifting\b",
            r"\bmake me smile\b",
            r"\bmakes? me happy\b",
            r"\bbrighten my day\b",
            r"\bforget (?:a|my) bad day\b",
            r"\bmood achha\b",
            r"\bkuch achha dikhao\b",
            r"\bhasna hai\b",
            r"\bhasi mazak\b",
            r"\bcheer me up\b",
        ],
        "cute_romance": [
            r"\bcute romance\b",
            r"\bcute love story\b",
            r"\bsweet romance\b",
            r"\badorable couple\b",
            r"\binnocent love\b",
            r"\bpyari si love story\b",
            r"\bcute romantic\b",
            r"\bsomething romantic and cute\b",
        ],
        "intense_romance": [
            r"\bintense romance\b",
            r"\bintense love story\b",
            r"\bpassionate love\b",
            r"\bdeep love story\b",
            r"\bstrong romantic story\b",
        ],
        "heartbreaking_romance": [
            r"\bheartbreaking romance\b",
            r"\bsad love story\b",
            r"\btragic love story\b",
            r"\bone[- ]sided love\b",
            r"\bseparation love story\b",
            r"\bdard bhari love story\b",
        ],
        "bittersweet": [
            r"\bbittersweet\b",
            r"\bhappy and sad\b",
            r"\bmixed emotions\b",
        ],
        "comforting": [
            r"\bcomfort movie\b",
            r"\bsomething comforting\b",
            r"\bcomforting movie\b",
            r"\bfeel understood\b",
            r"\bsukoon dene wali\b",
        ],
        "healing": [
            r"\bhealing movie\b",
            r"\bmovies? about healing\b",
            r"\bmove on\b",
            r"\bhelp me heal\b",
            r"\bself healing\b",
            r"\bstarting over\b",
        ],
        "escapist": [
            r"\bneed a distraction\b",
            r"\bdistract me\b",
            r"\bsomething to escape\b",
            r"\bforget everything\b",
            r"\bforget my bad day\b",
            r"\btake my mind off\b",
            r"\bget my mind off\b",
            r"\btimepass\b",
            r"\bmind divert\b",
            r"\bdimaag hatana\b",
        ],
        "motivational": [
            r"\bmotivational movies?\b",
            r"\bneed motivation\b",
            r"\bboost my motivation\b",
            r"\bnever give up\b",
            r"\bovercoming failure\b",
            r"\bmotivate me\b",
        ],
        "inspirational": [
            r"\binspirational movies?\b",
            r"\binspire me\b",
            r"\binspiring story\b",
            r"\bcourage and determination\b",
        ],
        "nostalgic": [
            r"\bnostalgic movies?\b",
            r"\bchildhood memories\b",
            r"\bschool days\b",
            r"\bpurani yaadein\b",
            r"\bold memories\b",
            r"\bnostalgia\b",
        ],
        "adventure": [
            r"\badventure movies?\b",
            r"\bsomething adventurous\b",
            r"\bexploration and discovery\b",
        ],
        "psychological_thriller": [
            r"\bpsychological thriller\b",
            r"\bmind games\b",
            r"\bpsychological suspense\b",
        ],
        "mind_bending": [
            r"\bmind[- ]bending\b",
            r"\bplot twists?\b",
            r"\bmake me think\b",
            r"\bcomplex story\b",
            r"\bunexpected twists?\b",
            r"\bunexpected endings?\b",
        ],
        "dark_comedy": [
            r"\bdark comedy\b",
            r"\bdark humour\b",
            r"\bdark humor\b",
        ],
        "suspenseful": [
            r"\bsuspenseful\b",
            r"\bfull of suspense\b",
            r"\bkeep me guessing\b",
        ],
        "mysterious": [
            r"\bmysterious movies?\b",
            r"\bmystery movies?\b",
            r"\bsolve a mystery\b",
        ],
        "revenge_driven": [
            r"\brevenge movies?\b",
            r"\bstories about revenge\b",
            r"\brevenge story\b",
        ],
        "relaxing": [
            r"\brelaxing movies?\b",
            r"\bsomething relaxing\b",
            r"\bcalm movie\b",
            r"\bpeaceful movie\b",
        ],
        "empowering": [
            r"\bempowering movies?\b",
            r"\bmake me feel powerful\b",
            r"\bbuild my confidence\b",
        ],
        "wholesome": [
            r"\bwholesome movies?\b",
            r"\bwholesome story\b",
            r"\bsomething wholesome\b",
        ],
        "tragic": [
            r"\btragic movies?\b",
            r"\btragic story\b",
            r"\btragic ending\b",
        ],
        "playful": [
            r"\bplayful movies?\b",
            r"\blighthearted and fun\b",
            r"\bsomething playful\b",
            r"\bsomething funny\b",
            r"\bfunny movies?\b",
            r"\bhumorous movies?\b",
        ],
        "emotionally_intense": [
            r"\bemotionally intense\b",
            r"\bpowerful emotional story\b",
            r"\bdeep emotional experience\b",
        ],
    }

    detected = []

    for experience, expressions in patterns.items():
        # Reject labels that are not part of the taxonomy.
        if experience not in EMOTIONAL_EXPERIENCES:
            continue

        if any(re.search(pattern, message) for pattern in expressions):
            detected.append(experience)

    return detected


# ============================================================
# 2.4 DESIRED EMOTION DETECTION
# ============================================================

def detect_target_emotion(user_message: str) -> Optional[str]:
    """Detect the emotion the user wants to feel."""

    if not isinstance(user_message, str):
        return None

    message = user_message.lower()

    patterns = {
        "happiness": [
            r"\bmake me happy\b",
            r"\bi want to feel happy\b",
            r"\bi want happiness\b",
            r"\bcheer me up\b",
            r"\blift my mood\b",
            r"\bfeel better\b",
            r"\bmood achha karo\b",
            r"\bkhush kar do\b",
            r"\bmujhe khush hona hai\b",
        ],
        "peace": [
            r"\bi want peace\b",
            r"\bhelp me relax\b",
            r"\bi want to feel calm\b",
            r"\bneed some peace\b",
            r"\bmujhe sukoon chahiye\b",
        ],
        "motivation": [
            r"\bi want motivation\b",
            r"\bmotivate me\b",
            r"\bi want to feel motivated\b",
        ],
        "hope": [
            r"\bgive me hope\b",
            r"\bi want to feel hopeful\b",
            r"\bmake me hopeful\b",
        ],
        "confidence": [
            r"\bboost my confidence\b",
            r"\bi want to feel confident\b",
            r"\bmake me confident\b",
        ],
        "excitement": [
            r"\bi want excitement\b",
            r"\bi want to feel excited\b",
            r"\bmake me excited\b",
        ],
        "love": [
            r"\bi want to feel loved\b",
            r"\bi want to experience love\b",
        ],
    }

    for emotion, expressions in patterns.items():
        if (
            emotion in PRIMARY_EMOTIONS
            and any(re.search(p, message) for p in expressions)
        ):
            return emotion

    return None


def detect_desired_emotions(user_message: str) -> List[str]:
    """
    Detect explicitly requested emotions.

    Does not classify the user's current emotional state.
    """

    if not isinstance(user_message, str):
        return []

    message = user_message.lower()

    patterns = {
        "sadness": [
            r"\bsad movies?\b",
            r"\bsomething sad\b",
            r"\bi want a sad film\b",
        ],
        "happiness": [
            r"\bhappy movies?\b",
            r"\bsomething happy\b",
            r"\bmovies? that make me smile\b",
            r"\bmakes? me happy\b",
        ],
        "fear": [
            r"\bscary movies?\b",
            r"\bsomething scary\b",
        ],
        "excitement": [
            r"\bexciting movies?\b",
            r"\bthrilling movies?\b",
            r"\bsomething thrilling\b",
            r"\bmakes? me feel excited\b",
        ],
        "love": [
            r"\bmovies? about love\b",
            r"\bromantic movies?\b",
            r"\blove stories\b",
        ],
        "motivation": [
            r"\bmovies? that motivate me\b",
            r"\bmovies? that inspire me\b",
        ],
    }

    return [
        emotion
        for emotion, expressions in patterns.items()
        if emotion in PRIMARY_EMOTIONS
        and any(re.search(p, message) for p in expressions)
    ]


def get_emotions_for_experiences(
    experiences: List[str],
) -> List[str]:
    """Get related emotions from the actual experience taxonomy."""

    emotions = []

    for experience in experiences:
        data = EMOTIONAL_EXPERIENCES.get(experience, {})

        for emotion in data.get("emotions", []):
            if emotion in PRIMARY_EMOTIONS and emotion not in emotions:
                emotions.append(emotion)

    return emotions


# ============================================================
# 2.5 EMOTIONAL DIRECTION DETECTION
# ============================================================

def detect_emotion_direction(
    user_message: str,
    current_emotions: List[str],
    desired_emotions: List[str],
    desired_experiences: List[str],
    target_emotion: Optional[str],
) -> Optional[str]:
    """Determine the emotional direction requested by the user."""

    message = user_message.lower()

    escape_patterns = [
        r"\bdistract me\b",
        r"\bneed a distraction\b",
        r"\bforget everything\b",
        r"\bforget (?:a|my) bad day\b",
        r"\bforget my problems\b",
        r"\btake my mind off\b",
        r"\bescape reality\b",
        r"\bmind divert\b",
        r"\btimepass\b",
        r"\bdimaag hatana\b",
    ]

    change_patterns = [
        r"\bcheer me up\b",
        r"\bmake me happy\b",
        r"\bmake me feel better\b",
        r"\bfeel better\b",
        r"\blift my mood\b",
        r"\bchange my mood\b",
        r"\bimprove my mood\b",
        r"\bbrighten my day\b",
        r"\bturn my day around\b",
        r"\bforget a bad day\b",
    ]

    if any(re.search(p, message) for p in escape_patterns):
        return "ESCAPE"

    if any(re.search(p, message) for p in change_patterns):
        return "CHANGE"

    if (
        "tearjerker" in desired_experiences
        and any(e in current_emotions for e in ("sadness", "heartbreak"))
    ):
        return "INTENSIFY"

    if (
        "feel_good" in desired_experiences
        and any(
            e in current_emotions
            for e in (
                "sadness",
                "heartbreak",
                "stress",
                "anger",
                "loneliness",
                "anxiety",
            )
        )
    ):
        return "CHANGE"

    if current_emotions and target_emotion:
        if target_emotion in current_emotions:
            return "MAINTAIN"
        return "CHANGE"

    if current_emotions and desired_emotions:
        if any(e in desired_emotions for e in current_emotions):
            return "INTENSIFY"
        return "CHANGE"

    if (
        "tearjerker" in desired_experiences
        and current_emotions
    ):
        return "INTENSIFY"

    if desired_emotions or desired_experiences:
        return "EXPLORE"

    return None


# ============================================================
# 2.6 CORRECTION AND CONTEXT DETECTION
# ============================================================

def is_preference_correction(user_message: str) -> bool:
    """Detect an explicit correction to a previous preference."""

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
        r"\bi meant\b",
        r"\bno,?\s+i want\b",
        r"\bno,?\s+make it\b",
        r"\bnahi,?\s*(?:mujhe|main|ab|sirf)\b",
        r"\bnahin,?\s*(?:mujhe|main|ab|sirf)\b",
        r"\buski jagah\b",
        r"\biske bajay\b",
        r"\bchange karo\b",
        r"\bki jagah\b",
    ]

    message = user_message.lower()

    return any(re.search(p, message) for p in patterns)


def is_follow_up_request(user_message: str) -> bool:
    """Identify short follow-ups that should retain prior context."""

    if not isinstance(user_message, str):
        return False

    message = user_message.lower().strip()

    patterns = [
        r"^show me more\b",
        r"^give me more\b",
        r"^recommend more\b",
        r"^more\s+(?:movies|films|options)\b",
        r"^another\s+(?:one|movie|film)\b",
        r"^anything else\b",
        r"^what about\b",
        r"^how about\b",
        r"^and\s+(?:what|some|more|in|with|without)\b",
        r"^also\b",
        r"^same\b",
        r"^in\s+(?:19|20)\d{2}\b",
        r"^between\s+(?:19|20)\d{2}\b",
        r"^with\b",
        r"^without\b",
        r"^make it\b",
    ]

    return any(re.search(p, message) for p in patterns)


def is_new_independent_request(user_message: str) -> bool:
    """
    Detect a new standalone request.

    A new recommendation request should not inherit unrelated
    constraints from the previous recommendation.
    """

    if not isinstance(user_message, str):
        return False

    message = user_message.lower().strip()

    if is_follow_up_request(message):
        return False

    patterns = [
        r"\brecommend\b",
        r"\bsuggest\b",
        r"\bshow me\b",
        r"\bfind me\b",
        r"\bgive me\b",
        r"\blooking for\b",
        r"\bi want\b",
        r"\bi need\b",
        r"\bmovies?\b",
        r"\bfilms?\b",
        r"\bmovie about\b",
    ]

    return any(re.search(p, message) for p in patterns)


# ============================================================
# 2.7 STRUCTURED MOVIE REQUIREMENTS
# ============================================================

def extract_structured_constraints(
    user_message: str,
) -> Dict[str, Any]:
    """Extract explicit numeric and metadata constraints."""

    if not isinstance(user_message, str):
        return {}

    message = user_message.lower()
    result: Dict[str, Any] = {}

    # GENRE EXTRACTION
    # Extract explicit movie genres independently from emotions.
    genre_patterns = {
        "Action": r"\baction\b",
        "Adventure": r"\badventure\b",
        "Animation": r"\b(?:animation|animated)\b",
        "Comedy": r"\b(?:comedy|comedies|funny|humorous)\b",
        "Crime": r"\bcrime\b",
        "Documentary": r"\bdocumentar(?:y|ies)\b",
        "Drama": r"\bdrama\b",
        "Family": r"\bfamily\b",
        "Fantasy": r"\bfantasy\b",
        "History": r"\bhistorical?\b",
        "Horror": r"\bhorror\b",
        "Music": r"\b(?:music|musical)\b",
        "Mystery": r"\bmystery\b",
        "Romance": r"\b(?:romance|romantic|rom[- ]?com)\b",
        "Science Fiction": r"\b(?:sci[- ]?fi|science fiction)\b",
        "Thriller": r"\bthriller\b",
        "War": r"\bwar\b",
        "Western": r"\bwestern\b",
    }

    detected_genres = [
        genre
        for genre, pattern in genre_patterns.items()
        if (
            re.search(pattern, message)
            and not _is_negated_preference(message, pattern)
        )
    ]

    if detected_genres:
        result["genres"] = detected_genres

    # Explicit story-style preferences.
    story_preference_patterns = {
        "light_hearted": r"\blight[- ]?hearted\b",
        "dark_comedy": r"\bdark\s+comed(?:y|ies)\b",
    }

    detected_story_preferences = [
        preference
        for preference, pattern in story_preference_patterns.items()
        if re.search(pattern, message)
    ]

    if detected_story_preferences:
        result["story_preferences"] = detected_story_preferences

    # RATING RANGE
    rating_range = re.search(
        r"(?:rating|rated)\s*(?:between|from)\s*"
        r"(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*"
        r"(\d+(?:\.\d+)?)",
        message,
    )

    if rating_range:
        first = float(rating_range.group(1))
        second = float(rating_range.group(2))
        result["min_rating"] = min(first, second)
        result["max_rating"] = max(first, second)

    else:
        # Natural-language rating thresholds: "rated 7 or higher", "7+".
        rating_threshold = re.search(
            r"\b(?:rating\s*(?:of\s*)?|rated\s*)?"
            r"(\d+(?:\.\d+)?)\s*"
            r"(?:or higher|or above|and above|or more|\+)",
            message,
        )

        rating_ceiling = re.search(
            r"\b(?:rating\s*(?:of\s*)?|rated\s*)?"
            r"(\d+(?:\.\d+)?)\s*"
            r"(?:or lower|or below|and below|or less)",
            message,
        )

        if rating_threshold:
            result["min_rating"] = float(rating_threshold.group(1))

        elif rating_ceiling:
            result["max_rating"] = float(rating_ceiling.group(1))

        rating_patterns = [
            (
                r"(?:rating|rated)\s*(?:above|over|greater than|more than|>)\s*(\d+(?:\.\d+)?)",
                "min_rating",
                "strict",
            ),
            (
                r"(?:rating|rated)\s*(?:at least|minimum|min(?:imum)?\.?|>=)\s*(\d+(?:\.\d+)?)",
                "min_rating",
                "inclusive",
            ),
            (
                r"(?:rating|rated)\s*(?:below|under|less than|<)\s*(\d+(?:\.\d+)?)",
                "max_rating",
                "strict",
            ),
            (
                r"(?:rating|rated)\s*(?:at most|maximum|max(?:imum)?\.?|<=)\s*(\d+(?:\.\d+)?)",
                "max_rating",
                "inclusive",
            ),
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

    # RUNTIME
    runtime_units = r"(hours?|hrs?|h|minutes?|mins?|min)"

    def convert_runtime(amount, unit):
        amount = float(amount)

        if unit and unit.startswith(("h", "hr")):
            amount *= 60

        return int(amount) if amount.is_integer() else amount

    # Extract ranges first: between 90 and 130 minutes.
    runtime_range = re.search(
        rf"\b(?:between|from)\s*"
        rf"(\d+(?:\.\d+)?)\s*({runtime_units})?\s*"
        rf"(?:and|to|-)\s*"
        rf"(\d+(?:\.\d+)?)\s*({runtime_units})\b",
        message,
    )

    if runtime_range:
        first = convert_runtime(
            runtime_range.group(1),
            runtime_range.group(3) or runtime_range.group(5),
        )
        second = convert_runtime(
            runtime_range.group(4),
            runtime_range.group(5),
        )

        result["min_runtime"] = min(first, second)
        result["max_runtime"] = max(first, second)

    else:
        runtime_max = re.search(
            rf"(?:under|below|less than|shorter than|maximum|max(?:imum)?|at most|<)\s*"
            rf"(\d+(?:\.\d+)?)\s*{runtime_units}",
            message,
        )

        runtime_min = re.search(
            rf"(?:over|above|more than|longer than|at least|minimum|min(?:imum)?\.?|>)\s*"
            rf"(\d+(?:\.\d+)?)\s*{runtime_units}",
            message,
        )

        if runtime_max:
            result["max_runtime"] = convert_runtime(
                runtime_max.group(1),
                runtime_max.group(2),
            )

        if runtime_min:
            result["min_runtime"] = convert_runtime(
                runtime_min.group(1),
                runtime_min.group(2),
            )

    # YEAR RANGE
    year_range = re.search(
        r"\b(?:between|from)?\s*((?:19|20)\d{2})"
        r"\s*(?:and|to|-)\s*((?:19|20)\d{2})\b",
        message,
    )

    if year_range:
        first = int(year_range.group(1))
        second = int(year_range.group(2))
        result["min_year"] = min(first, second)
        result["max_year"] = max(first, second)

    else:
        after_year = re.search(
            r"\b(?:after|later than|newer than)\s*((?:19|20)\d{2})\b",
            message,
        )

        before_year = re.search(
            r"\b(?:before|earlier than|older than)\s*((?:19|20)\d{2})\b",
            message,
        )

        since_year = re.search(
            r"\bsince\s*((?:19|20)\d{2})\b",
            message,
        )

        from_onwards_year = re.search(
            r"\b(?:from|starting from|starting in)\s+"
            r"((?:19|20)\d{2})\s+"
            r"(?:onwards?|forward)\b",
            message,
        )

        until_year = re.search(
            r"\b(?:until|up to|through)\s*((?:19|20)\d{2})\b",
            message,
        )

        exact_year = re.search(
            r"\b(?:released in|release year)\s*((?:19|20)\d{2})\b",
            message,
        )

        if after_year:
            result["min_year"] = int(after_year.group(1)) + 1

        elif before_year:
            result["max_year"] = int(before_year.group(1)) - 1

        elif since_year:
            result["min_year"] = int(since_year.group(1))

        elif from_onwards_year:
            result["min_year"] = int(from_onwards_year.group(1))

        elif until_year:
            result["max_year"] = int(until_year.group(1))

        elif exact_year:
            result["release_year"] = int(exact_year.group(1))

        else:
            year_match = re.search(r"\b((?:19|20)\d{2})\b", message)

            movie_words = re.search(
                r"\b(?:movies?|films?|cinema|bollywood|hollywood)\b",
                message,
            )

            if year_match and movie_words:
                result["release_year"] = int(year_match.group(1))

    # ENDING
    ending_match = re.search(
        r"\b(happy|positive|feel[- ]good|comforting|reassuring|"
        r"sad|tragic|unhappy|bittersweet|hopeful|open|good)"
        r"\s+endings?\b",
        message,
    )

    if ending_match:
        ending_word = ending_match.group(1)
        preceding_text = message[:ending_match.start()]

        is_negated = bool(re.search(
            r"\b(?:without|not|no|don't want|do not want|avoid)"
            r"(?:\W+\w+){0,3}\W*$",
            preceding_text,
        ))

        if not is_negated:
            aliases = {
                "positive": "happy",
                "good": "happy",
                "feel-good": "happy",
                "comforting": "happy",
                "reassuring": "happy",
                "unhappy": "sad",
            }
            preference = aliases.get(ending_word, ending_word)

            result["ending_preference"] = preference

            if preference == "happy":
                result["is_happy_ending"] = True
            elif preference in ("sad", "tragic"):
                result["is_happy_ending"] = False

    # CONTENT RATING
    content_rating_match = re.search(
        r"\b(PG-13|NC-17|PG|G|R|U|UA)\b",
        user_message,
        re.IGNORECASE,
    )

    if content_rating_match:
        result["content_rating"] = content_rating_match.group(1).upper()

    # STREAMING PROVIDERS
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
    Merge preferences without contaminating new independent searches.

    Follow-ups retain context.
    Explicit corrections replace previous preferences.
    New independent requests start with fresh preferences.
    """

    extracted_data = dict(extracted_data)

    if not isinstance(conversation_context, dict):
        conversation_context = {}

    preferences = conversation_context.get("preferences", {})

    if not isinstance(preferences, dict):
        preferences = {}

    correction = is_preference_correction(user_message)
    new_request = is_new_independent_request(user_message)

    # A new independent request should not inherit old filters.
    if new_request:
        preferences = {}

    # CURRENT EMOTIONS
    new_current_emotions = clean_list(
        extracted_data.get("current_emotions")
    )

    detected_current = detect_current_emotions(user_message)

    new_current_emotions = merge_unique(
        new_current_emotions,
        detected_current,
    )

    current_emotion = extracted_data.get("current_emotion")

    if not has_value(current_emotion) and new_current_emotions:
        current_emotion = new_current_emotions[0]

    if not has_value(current_emotion) and not new_request:
        current_emotion = conversation_context.get("current_mood")

    if not new_current_emotions and has_value(current_emotion):
        new_current_emotions = [current_emotion]

    extracted_data["current_emotion"] = current_emotion
    extracted_data["current_emotions"] = new_current_emotions

    # DESIRED EXPERIENCES AND EMOTIONS
    new_experiences = clean_list(
        extracted_data.get("desired_experiences")
    )

    new_emotions = clean_list(
        extracted_data.get("desired_emotions")
    )

    # Preserve explicitly detected genre preferences.
    new_genres = clean_list(
        extracted_data.get("genres")
    )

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
        extracted_data["desired_experiences"] = new_experiences
        extracted_data["desired_emotions"] = new_emotions

    elif not correction and not new_request:
        extracted_data["desired_experiences"] = old_experiences
        extracted_data["desired_emotions"] = old_emotions

    else:
        extracted_data["desired_experiences"] = []
        extracted_data["desired_emotions"] = []

    # TARGET EMOTION AND DIRECTION
    if not has_value(extracted_data.get("target_emotion")):
        if not new_request and not correction:
            extracted_data["target_emotion"] = (
                conversation_context.get("target_mood")
            )
        else:
            extracted_data["target_emotion"] = None

    if not has_value(extracted_data.get("emotion_direction")):
        if not new_request and not correction:
            extracted_data["emotion_direction"] = (
                conversation_context.get("emotion_direction")
            )
        else:
            extracted_data["emotion_direction"] = None

    # GENRES
    old_genres = clean_list(preferences.get("genres"))

    if new_genres:
        if correction:
            extracted_data["genres"] = new_genres
        else:
            extracted_data["genres"] = merge_unique(old_genres, new_genres)
    else:
        extracted_data["genres"] = (
            [] if correction or new_request else old_genres
        )

    # LANGUAGE
    language = extracted_data.get("language")
    explicit_language = detect_language(user_message)

    if explicit_language:
        language = explicit_language

    elif not has_value(language):
        language = (
            None if correction or new_request
            else preferences.get("language")
        )

    extracted_data["language"] = language

    # OTHER LIST PREFERENCES
    list_fields = [
        "story_preferences",
        "avoid",
        "themes",
        "keywords",
        "streaming_providers",
    ]

    for field in list_fields:
        new_values = clean_list(extracted_data.get(field))
        old_values = clean_list(preferences.get(field))

        if new_values:
            if correction:
                extracted_data[field] = new_values
            else:
                extracted_data[field] = merge_unique(
                    old_values,
                    new_values,
                )
        else:
            extracted_data[field] = (
                [] if correction or new_request else old_values
            )

    # STRUCTURED CONTENT SAFETY PREFERENCE
    new_safety = extracted_data.get("content_safety")
    old_safety = preferences.get("content_safety")

    if not isinstance(new_safety, dict):
        new_safety = {"strict": False, "exclude": []}

    if not isinstance(old_safety, dict):
        old_safety = {"strict": False, "exclude": []}

    new_exclusions = clean_list(new_safety.get("exclude"))
    old_exclusions = clean_list(old_safety.get("exclude"))

    if new_safety.get("strict") is True and new_exclusions:
        exclusions = (
            new_exclusions
            if correction or new_request
            else merge_unique(old_exclusions, new_exclusions)
        )
        extracted_data["content_safety"] = {
            "strict": bool(exclusions),
            "exclude": exclusions,
        }
    elif correction or new_request:
        extracted_data["content_safety"] = {
            "strict": False,
            "exclude": [],
        }
    else:
        extracted_data["content_safety"] = {
            "strict": old_safety.get("strict") is True and bool(old_exclusions),
            "exclude": old_exclusions,
        }

    # OTHER SCALAR PREFERENCES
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

    for field in scalar_fields:
        new_value = extracted_data.get(field)

        if has_value(new_value):
            continue

        if correction or new_request:
            extracted_data[field] = None
        else:
            extracted_data[field] = preferences.get(field)

    return extracted_data


# ============================================================
# 4. DETERMINE REQUEST TYPE
# ============================================================

def determine_request_type(
    intent: str,
    classification: Dict[str, Any],
    extracted_data: Dict[str, Any],
) -> str:
    """Resolve the downstream request type."""

    # An explicit general-conversation intent must not inherit
    # a recommendation type from previous emotional preferences.
    if intent == "general_conversation":
        return "general"

    classified_type = classification.get("request_type")

    if has_value(classified_type):
        return classified_type

    intent_mapping = {
        "emotion_based_recommendation": "emotion_based",
        "mood_transformation": "mood_transformation",
        "genre_based_recommendation": "genre_based",
        "story_based_recommendation": "story_based",
        "movie_search": "movie_search",
        "movie_title_search": "movie_title_search",
        "movie_details": "movie_details",
        "movie_comparison": "movie_comparison",
        "general_conversation": "general",
    }

    if intent in intent_mapping:
        return intent_mapping[intent]

    if extracted_data.get("movie_title_query"):
        return "movie_title_search"

    if extracted_data.get("genres"):
        return "genre_based"

    if (
        extracted_data.get("desired_emotions")
        or extracted_data.get("desired_experiences")
    ):
        return "emotion_based"

    return "general"



# ============================================================
# AMBIGUOUS SINGLE-WORD MOOD / MOVIE QUERIES
# ============================================================

AMBIGUOUS_MOOD_WORDS = {
    "happy", "happiness", "sad", "sadness", "love",
    "romance", "heartbreak", "lonely", "loneliness",
    "hope", "peace", "fear", "anger", "nostalgia",
    "healing", "motivation",
}


def detect_ambiguous_single_word_query(message: str):
    """Identify a standalone word that could mean a movie or a mood."""

    if not isinstance(message, str):
        return None

    normalized = message.strip().lower().strip("?!., ")

    if normalized in AMBIGUOUS_MOOD_WORDS:
        return normalized

    return None


# ============================================================


def detect_requested_count(user_message: str):
    """Extract an explicitly requested movie count."""

    if not isinstance(user_message, str):
        return None

    message = user_message.lower().strip()

    words = {
        "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18,
        "nineteen": 19, "twenty": 20,
    }

    token = r"(?:\d{1,3}|" + "|".join(words) + r")"

    patterns = [
        rf"\b(?:top|best)\s+(?P<count>{token})\b",
        rf"\b(?:give|show|recommend|suggest|find)\s+"
        rf"(?:me\s+)?(?P<count>{token})\b",
        rf"\b(?P<count>{token})\b"
        rf"(?:\s+[\w-]+){{0,3}}\s+"
        rf"\b(?:movies?|films?|recommendations?)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, message)

        if match:
            value = match.group("count")
            count = int(value) if value.isdigit() else words[value]

            if 1 <= count <= 100:
                return count

    return None


# 5. PARSE USER QUERY
# ============================================================

def parse_user_query(
    user_message: str,
    conversation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Main hybrid query parsing pipeline.

    1. Gemini extracts natural-language intent.
    2. Python extracts explicit movie constraints.
    3. Deterministic emotion detection supplements Gemini.
    4. Conversation context is merged safely.
    5. Intent and request type are resolved.
    6. Emotion classification is performed.
    7. Mood strategy is generated.
    8. Emotion-to-movie mapping is generated.
    9. A structured query is returned.
    """

    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("User message cannot be empty.")

    user_message = user_message.strip()

    # STEP 1: GEMINI EXTRACTION
    try:
        extracted_data = extract_emotion_and_intent(
            user_message=user_message,
            conversation_context=conversation_context,
        )

        if not isinstance(extracted_data, dict):
            extracted_data = {}

    except Exception:
        logger.exception(
            "Emotion extraction failed. Using deterministic fallback."
        )
        extracted_data = {}

    extracted_data = dict(extracted_data)

    # Validate Gemini ending preferences against the user's actual wording.
    explicit_ending = re.search(
        r"\b(?:happy|positive|feel[- ]good|sad|tragic|unhappy|"
        r"bittersweet|hopeful|open|good)\s+ending\b",
        user_message,
        re.IGNORECASE,
    )

    if not explicit_ending:
        extracted_data["ending_preference"] = None
        extracted_data["is_happy_ending"] = None

    # STEP 2: DETERMINISTIC CONSTRAINT EXTRACTION
    deterministic_constraints = extract_structured_constraints(
        user_message
    )

    deterministic_story_preferences = (
        deterministic_constraints.pop("story_preferences", [])
    )

    extracted_data.update(deterministic_constraints)

    merged_story_preferences = merge_unique(
        clean_list(extracted_data.get("story_preferences")),
        deterministic_story_preferences,
    )

    canonical_story_preferences = []
    seen_story_preferences = set()

    for preference in merged_story_preferences:
        normalized = preference.strip().lower().replace("-", "_").replace(" ", "_")

        if normalized in {"lighthearted", "light_hearted"}:
            preference = "light_hearted"

        key = preference.lower()

        if key not in seen_story_preferences:
            canonical_story_preferences.append(preference)
            seen_story_preferences.add(key)

    extracted_data["story_preferences"] = canonical_story_preferences

    # STEP 3: CURRENT EMOTIONS
    detected_current_emotions = detect_current_emotions(
        user_message
    )

    extracted_data["current_emotions"] = merge_unique(
        clean_list(extracted_data.get("current_emotions")),
        detected_current_emotions,
    )

    if (
        not has_value(extracted_data.get("current_emotion"))
        and detected_current_emotions
    ):
        extracted_data["current_emotion"] = (
            detected_current_emotions[0]
        )

    # STEP 4: DESIRED EXPERIENCES
    detected_experiences = detect_desired_experiences(
        user_message
    )

    extracted_data["desired_experiences"] = merge_unique(
        clean_list(extracted_data.get("desired_experiences")),
        detected_experiences,
    )

    # STEP 5: DESIRED EMOTIONS
    detected_desired_emotions = detect_desired_emotions(
        user_message
    )

    extracted_data["desired_emotions"] = merge_unique(
        clean_list(extracted_data.get("desired_emotions")),
        detected_desired_emotions,
    )

    # STEP 6: TARGET EMOTION
    detected_target = detect_target_emotion(user_message)

    if detected_target:
        extracted_data["target_emotion"] = detected_target

        extracted_data["desired_emotions"] = merge_unique(
            clean_list(extracted_data.get("desired_emotions")),
            [detected_target],
        )

    # STEP 7: MAP EXPERIENCE TO RELATED EMOTIONS
    experience_emotions = get_emotions_for_experiences(
        clean_list(extracted_data.get("desired_experiences"))
    )

    extracted_data["desired_emotions"] = merge_unique(
        clean_list(extracted_data.get("desired_emotions")),
        experience_emotions,
    )

    # STEP 8: EMOTIONAL DIRECTION
    direction = detect_emotion_direction(
        user_message=user_message,
        current_emotions=clean_list(
            extracted_data.get("current_emotions")
        ),
        desired_emotions=clean_list(
            extracted_data.get("desired_emotions")
        ),
        desired_experiences=clean_list(
            extracted_data.get("desired_experiences")
        ),
        target_emotion=extracted_data.get("target_emotion"),
    )

    if direction:
        extracted_data["emotion_direction"] = direction

    # STEP 9: EXPLICIT LANGUAGE OVERRIDE
    explicit_language = detect_language(user_message)

    if explicit_language:
        extracted_data["language"] = explicit_language

    # STEP 10: SAVE LATEST EXTRACTION
    latest_extraction = dict(extracted_data)

    # STEP 11: MERGE CONVERSATION CONTEXT
    extracted_data = apply_conversation_context(
        extracted_data=extracted_data,
        conversation_context=conversation_context,
        user_message=user_message,
    )

    # STEP 12: RECHECK DIRECTION AFTER CONTEXT MERGE
    # Only use a newly detected direction here; do not invent one
    # from an old mood when the current request is independent.
    direction = detect_emotion_direction(
        user_message=user_message,
        current_emotions=clean_list(
            extracted_data.get("current_emotions")
        ),
        desired_emotions=clean_list(
            extracted_data.get("desired_emotions")
        ),
        desired_experiences=clean_list(
            extracted_data.get("desired_experiences")
        ),
        target_emotion=extracted_data.get("target_emotion"),
    )

    if direction:
        extracted_data["emotion_direction"] = direction

    # STEP 13: DETERMINE INTENT
    ambiguous_word = detect_ambiguous_single_word_query(user_message)

    if ambiguous_word:
        extracted_data["intent"] = "general_conversation"
        extracted_data["needs_clarification"] = True
        extracted_data["clarification_question"] = (
            f"Do you mean a movie titled '{user_message.strip()}', "
            f"or would you like movie recommendations that make you feel "
            f"{ambiguous_word}?"
        )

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

    intent = str(
        extracted_data.get("intent") or "general_conversation"
    ).strip().lower()

    needs_clarification = bool(
        extracted_data.get("needs_clarification")
        or extracted_data.get("clarification_needed")
    )

    # Only promote extracted preferences when the user actually
    # requests a movie, rather than merely sharing feelings or tastes.
    explicit_movie_request = bool(re.search(
        r"\b(recommend|suggest|show me|find me|search for|"
        r"look for|give me|list|movies about|films about|"
        r"movie about|films related to|movies related to|"
        r"similar to|movies like|films like)\b",
        user_message,
        re.IGNORECASE,
    ))

    # Support natural Hinglish recommendation requests.
    if re.search(
        r"^(?:mujhe\s+)?kuch\s+.+\s+dikhao$",
        user_message.strip(),
        re.IGNORECASE,
    ):
        explicit_movie_request = True

    # "I want a comedy to forget my bad day" is also an explicit
    # movie request even though it does not use "recommend".
    if genres and re.search(
        r"\b(?:i|we)\s+(?:really\s+)?want\s+(?:a|an|some)\b",
        user_message,
        re.IGNORECASE,
    ):
        explicit_movie_request = True

    # "I want a movie that makes me happy" is an explicit
    # recommendation request when an emotional preference is detected.
    if (desired_emotions or desired_experiences) and re.search(
        r"\b(?:i|we)\s+(?:really\s+)?want\s+(?:a|an|some)\s+"
        r"(?:good\s+)?(?:movie|film)\b",
        user_message,
        re.IGNORECASE,
    ):
        explicit_movie_request = True

    # Preserve explicit details and comparison requests.
    if (
        intent not in ("movie_details", "movie_comparison")
        and not needs_clarification
    ):
        ending_preference = extracted_data.get("ending_preference")

        has_movie_filters = any(
            extracted_data.get(field) is not None
            for field in (
                "release_year",
                "min_year",
                "max_year",
                "min_runtime",
                "max_runtime",
                "min_rating",
                "max_rating",
                "language",
                "content_rating",
            )
        ) or (
            ending_preference not in (None, "", "any")
        ) or (
            extracted_data.get("is_happy_ending") is not None
        ) or bool(
            clean_list(extracted_data.get("avoid"))
        ) or bool(
            clean_list(extracted_data.get("streaming_providers"))
        )

        direction = extracted_data.get("emotion_direction")

        if explicit_movie_request:
            if direction in ("CHANGE", "INTENSIFY", "ESCAPE"):
                intent = "mood_transformation"

            elif desired_emotions or desired_experiences:
                intent = "emotion_based_recommendation"

            elif genres:
                intent = "genre_based_recommendation"

            elif story_preferences:
                intent = "story_based_recommendation"

            elif has_movie_filters:
                intent = "movie_search"

            elif (
                intent == "general_conversation"
                and extracted_data.get("movie_title_query")
            ):
                intent = "movie_title_search"

        elif intent in (
            "mood_transformation",
            "mixed_emotion_recommendation",
            "emotion_based_recommendation",
            "genre_based_recommendation",
            "story_based_recommendation",
        ) or (
            intent == "movie_search"
            and not extracted_data.get("movie_title_query")
            and not has_movie_filters
        ):
            intent = "general_conversation"

    extracted_data["intent"] = intent

    # STEP 14: EMOTION CLASSIFICATION
    try:
        classification = classify_emotion_request(
            extracted_data
        )

        if not isinstance(classification, dict):
            classification = {}

    except Exception:
        logger.exception("Emotion classification failed.")
        classification = {}

    # STEP 15: MOOD STRATEGY
    try:
        mood_strategy = build_mood_strategy(classification)

        if not isinstance(mood_strategy, dict):
            mood_strategy = {}

    except Exception:
        logger.exception("Mood strategy generation failed.")
        mood_strategy = {}

    # STEP 16: EMOTION MAPPING
    try:
        emotion_mapping = map_user_preferences(classification)

        if not isinstance(emotion_mapping, dict):
            emotion_mapping = {}

    except Exception:
        logger.exception("Emotion mapping failed.")
        emotion_mapping = {}

    # STEP 17: REQUEST TYPE
    request_type = determine_request_type(
        intent=intent,
        classification=classification,
        extracted_data=extracted_data,
    )

    # STEP 18: FINAL STRUCTURED QUERY
    query = get_default_query()

    query.update({
        "intent": intent,
        "requested_count": detect_requested_count(user_message),
        "request_type": request_type,

        "current_emotion": extracted_data.get("current_emotion"),
        "current_emotions": clean_list(
            extracted_data.get("current_emotions")
        ),

        "desired_emotions": clean_list(
            extracted_data.get("desired_emotions")
        ),
        "desired_experiences": clean_list(
            extracted_data.get("desired_experiences")
        ),

        "target_emotion": extracted_data.get("target_emotion"),
        "emotion_direction": extracted_data.get("emotion_direction"),

        "recommendation_strategy": mood_strategy.get(
            "strategy",
            "general_recommendation",
        ),

        "genres": clean_list(extracted_data.get("genres")),
        "language": extracted_data.get("language"),

        "story_preferences": clean_list(
            extracted_data.get("story_preferences")
        ),

        "ending_preference": (
            extracted_data.get("ending_preference") or "any"
        ),

        "duration_preference": extracted_data.get(
            "duration_preference"
        ),

        "intensity": extracted_data.get("intensity"),

        "release_year": extracted_data.get("release_year"),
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

        "is_happy_ending": normalize_boolean(
            extracted_data.get("is_happy_ending")
        ),

        "avoid": clean_list(extracted_data.get("avoid")),
        "content_safety": extracted_data.get(
            "content_safety", {"strict": False, "exclude": []}
        ),

        "movie_title_query": extracted_data.get("movie_title_query"),
        "movie_titles": clean_list(extracted_data.get("movie_titles"))[:5],

        "needs_clarification": (
            False
            if intent in ("movie_details", "movie_comparison")
            else (
                needs_clarification
                or bool(classification.get("needs_clarification"))
                or bool(mood_strategy.get("needs_clarification"))
            )
        ),

        "clarification_question": (
            None
            if intent in ("movie_details", "movie_comparison")
            else (
                extracted_data.get("clarification_question")
                or mood_strategy.get("clarification_question")
                or classification.get("clarification_question")
            )
        ),

        "emotion_mapping": emotion_mapping,
        "mood_strategy": mood_strategy,
        "raw_extraction": extracted_data,
        "latest_extraction": latest_extraction,
        "classification": classification,
    })

    logger.info(
        "Hybrid query parsed successfully. Intent=%s, request_type=%s",
        query["intent"],
        query["request_type"],
    )

    return query


# ============================================================
# 6. CHECK QUERY TYPE
# ============================================================

def is_movie_title_query(query: Dict[str, Any]) -> bool:
    """Check whether the user is searching for a specific movie."""

    if not isinstance(query, dict):
        return False

    return (
        query.get("request_type") == "movie_title_search"
        and bool(query.get("movie_title_query"))
    )


def is_recommendation_query(query: Dict[str, Any]) -> bool:
    """Check whether the user wants movie recommendations."""

    if not isinstance(query, dict):
        return False

    return query.get("request_type") in [
        "movie_search",
        "emotion_based",
        "mood_transformation",
        "story_based",
        "genre_based",
        "mixed_emotion",
    ]


# ============================================================
# 7. GET QUERY SUMMARY
# ============================================================

def get_query_summary(query: Dict[str, Any]) -> Dict[str, Any]:
    """Return important fields needed by downstream services."""

    if not isinstance(query, dict):
        raise ValueError("Query must be a dictionary.")

    return {
        "intent": query.get("intent"),
        "request_type": query.get("request_type"),

        "current_emotion": query.get("current_emotion"),
        "current_emotions": clean_list(
            query.get("current_emotions")
        ),

        "desired_emotions": clean_list(
            query.get("desired_emotions")
        ),
        "desired_experiences": clean_list(
            query.get("desired_experiences")
        ),

        "target_emotion": query.get("target_emotion"),
        "emotion_direction": query.get("emotion_direction"),

        "recommendation_strategy": query.get(
            "recommendation_strategy"
        ),

        "genres": clean_list(query.get("genres")),
        "language": query.get("language"),

        "release_year": query.get("release_year"),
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

        "avoid": clean_list(query.get("avoid")),
        "content_safety": query.get(
            "content_safety", {"strict": False, "exclude": []}
        ),
        "story_preferences": clean_list(
            query.get("story_preferences")
        ),

        "movie_title_query": query.get("movie_title_query"),

        "needs_clarification": query.get(
            "needs_clarification",
            False,
        ),
    }
