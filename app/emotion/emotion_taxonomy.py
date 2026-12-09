
"""
FeelFlix - Emotion Taxonomy

This file defines the emotional vocabulary used
by the FeelFlix Emotion Engine.

It helps the system understand:
- What the user currently feels
- What the user wants to experience
- What kind of movie experience they prefer
- Emotional combinations and intensity

IMPORTANT:
Current emotion and desired movie experience
must always remain separate.
"""


# ============================================================
# 1. PRIMARY EMOTIONS
# ============================================================

PRIMARY_EMOTIONS = {

    "happiness": {
        "description": "Positive, cheerful and joyful feelings",
        "subcategories": [
            "cheerful", "joyful", "playful", "excited",
            "lighthearted", "content", "optimistic",
        ],
    },

    "sadness": {
        "description": "Feelings of sadness, grief and emotional heaviness",
        "subcategories": [
            "deeply_sad", "melancholic", "heartbroken",
            "grieving", "disappointed", "emotionally_overwhelmed",
            "tearful",
        ],
    },

    "heartbreak": {
        "description": "Emotional pain related to love and relationships",
        "subcategories": [
            "lost_love", "one_sided_love", "separation",
            "betrayal", "unrequited_love", "moving_on",
            "healing_after_breakup",
        ],
    },

    "loneliness": {
        "description": "Feeling isolated, disconnected or misunderstood",
        "subcategories": [
            "feeling_alone", "feeling_unwanted",
            "feeling_misunderstood", "social_isolation",
            "searching_for_connection", "belonging",
        ],
    },

    "love": {
        "description": "Romantic affection, emotional connection and intimacy",
        "subcategories": [
            "cute_romance", "innocent_love", "intense_love",
            "passionate_love", "slow_burn_romance",
            "mature_romance", "unrequited_love",
            "second_chance_love", "comforting_romance",
            "bittersweet_romance",
        ],
    },

    "anger": {
        "description": "Feelings of frustration, rage or injustice",
        "subcategories": [
            "frustrated", "furious", "revenge", "betrayal",
            "injustice", "rebellion", "empowerment",
        ],
    },

    "fear": {
        "description": "Feelings of fear, uncertainty and psychological tension",
        "subcategories": [
            "scared", "anxious", "paranoid", "disturbed",
            "suspenseful", "psychological_fear", "survival_fear",
        ],
    },

    "excitement": {
        "description": "Desire for energy, adventure and thrilling experiences",
        "subcategories": [
            "adventurous", "thrilling", "adrenaline",
            "fast_paced", "mind_bending", "action_filled",
            "mysterious",
        ],
    },

    "motivation": {
        "description": "Desire for inspiration, ambition and personal growth",
        "subcategories": [
            "inspiring", "ambitious", "determined",
            "overcoming_failure", "personal_growth",
            "success", "self_belief",
        ],
    },

    "nostalgia": {
        "description": "Emotional connection with memories and the past",
        "subcategories": [
            "childhood_memories", "school_life",
            "old_friendships", "family_memories",
            "coming_of_age", "past_relationships",
            "simpler_times",
        ],
    },

    "peace": {
        "description": "Desire for calmness, comfort and emotional balance",
        "subcategories": [
            "calming", "comforting", "healing", "hopeful",
            "acceptance", "slow_living", "inner_peace", "warmth",
        ],
    },

    "stress": {
        "description": "Mental and emotional pressure, overload or tension",
        "subcategories": [
            "overwhelmed", "burned_out", "under_pressure",
            "mentally_exhausted", "tense",
        ],
    },

    "anxiety": {
        "description": "Worry, nervousness and uncertainty about situations",
        "subcategories": [
            "nervous", "worried", "restless", "uneasy",
            "panic", "anticipatory_anxiety",
        ],
    },

    "boredom": {
        "description": "Lack of interest, stimulation or engagement",
        "subcategories": [
            "uninterested", "restless", "unmotivated",
            "understimulated",
        ],
    },

    "confusion": {
        "description": "Uncertainty or difficulty understanding a situation",
        "subcategories": [
            "uncertain", "puzzled", "overthinking", "indecisive",
        ],
    },

    "frustration": {
        "description": "Feeling blocked, irritated or dissatisfied",
        "subcategories": [
            "irritated", "impatient", "disappointed", "fed_up",
        ],
    },

    "curiosity": {
        "description": "Interest in discovering, learning or exploring",
        "subcategories": [
            "inquisitive", "wonder", "exploration", "fascination",
        ],
    },

    "hope": {
        "description": "Optimism and belief in positive possibilities",
        "subcategories": [
            "hopeful", "encouraged", "optimistic", "looking_forward",
        ],
    },

    "confidence": {
        "description": "Self-belief, assurance and personal strength",
        "subcategories": [
            "self_assured", "empowered", "determined", "fearless",
        ],
    },

    "guilt": {
        "description": "Emotional discomfort related to regret or responsibility",
        "subcategories": [
            "regretful", "remorseful", "self_blame",
        ],
    },

    "jealousy": {
        "description": "Emotional response involving envy or insecurity",
        "subcategories": [
            "envious", "insecure", "possessive",
        ],
    },

    "surprise": {
        "description": "Reaction to unexpected events or discoveries",
        "subcategories": [
            "astonished", "amazed", "shocked", "speechless",
        ],
    },

    "disgust": {
        "description": "Strong aversion or repulsion",
        "subcategories": [
            "repulsed", "disturbed", "appalled",
        ],
    },
}


# ============================================================
# 2. MOVIE EMOTIONAL EXPERIENCES
# ============================================================

EMOTIONAL_EXPERIENCES = {

    "feel_good": {
        "description": "Movies that create a positive and uplifting feeling",
        "emotions": ["happiness", "peace"],
    },

    "cute_romance": {
        "description": "Sweet, innocent and adorable romantic experiences",
        "emotions": ["love", "happiness"],
    },

    "intense_romance": {
        "description": "Deep, passionate and emotionally powerful love stories",
        "emotions": ["love", "sadness"],
    },

    "heartbreaking_romance": {
        "description": "Romantic stories involving loss, separation or emotional pain",
        "emotions": ["love", "heartbreak", "sadness"],
    },

    "bittersweet": {
        "description": "A mixture of happiness and sadness",
        "emotions": ["happiness", "sadness", "nostalgia"],
    },

    "tearjerker": {
        "description": "Movies intended to create strong sadness and emotional release",
        "emotions": ["sadness", "heartbreak"],
    },

    "comforting": {
        "description": "Warm movies that make viewers feel understood and emotionally safe",
        "emotions": ["peace", "happiness"],
    },

    "healing": {
        "description": "Movies about recovery, acceptance and moving forward",
        "emotions": ["peace", "hope", "love"],
    },

    "escapist": {
        "description": "Entertaining movies that help viewers take a break from daily stress",
        "emotions": ["excitement", "happiness"],
    },

    "motivational": {
        "description": "Movies that inspire ambition, confidence and determination",
        "emotions": ["motivation", "hope"],
    },

    "nostalgic": {
        "description": "Movies that bring back memories of childhood, friendships or the past",
        "emotions": ["nostalgia", "happiness", "sadness"],
    },

    "revenge_driven": {
        "description": "Stories involving revenge, injustice and retaliation",
        "emotions": ["anger", "excitement"],
    },

    "psychological_thriller": {
        "description": "Stories involving suspense, mental tension and uncertainty",
        "emotions": ["fear", "excitement"],
    },

    "mind_bending": {
        "description": "Complex stories that challenge expectations and perception",
        "emotions": ["excitement", "curiosity"],
    },

    "dark_comedy": {
        "description": "Humor mixed with dark, disturbing or serious themes",
        "emotions": ["happiness", "fear", "anger"],
    },

    "adventure": {
        "description": "Stories involving exploration, discovery and excitement",
        "emotions": ["excitement", "happiness"],
    },

    "inspirational": {
        "description": "Stories about courage, overcoming obstacles and achievement",
        "emotions": ["motivation", "hope"],
    },

    "relaxing": {
        "description": "Movies that create a calm and stress-free experience",
        "emotions": ["peace", "happiness"],
    },

    "suspenseful": {
        "description": "Movies that create anticipation and tension",
        "emotions": ["fear", "excitement"],
    },

    "mysterious": {
        "description": "Stories involving secrets, puzzles and unexpected discoveries",
        "emotions": ["curiosity", "excitement"],
    },

    "empowering": {
        "description": "Stories that create confidence and personal strength",
        "emotions": ["confidence", "motivation"],
    },

    "wholesome": {
        "description": "Warm stories about kindness, relationships and positivity",
        "emotions": ["happiness", "peace", "love"],
    },

    "tragic": {
        "description": "Stories involving loss, suffering and tragic outcomes",
        "emotions": ["sadness", "heartbreak"],
    },

    "playful": {
        "description": "Lighthearted and fun experiences",
        "emotions": ["happiness", "excitement"],
    },

    "emotionally_intense": {
        "description": "Stories with powerful emotional moments",
        "emotions": ["sadness", "love", "anger"],
    },
}


# ============================================================
# 3. EMOTION DIRECTIONS
# ============================================================

EMOTION_DIRECTIONS = {

    "CHANGE": {
        "description": "The user wants to move from their current mood to another experience",
        "example": "I feel sad but want something cheerful.",
    },

    "MATCH": {
        "description": "The user explicitly wants a movie matching a particular emotion",
        "example": "I want a sad movie.",
    },

    "INTENSIFY": {
        "description": "The user wants a stronger version of an existing emotion",
        "example": "I am sad and want something that makes me cry more.",
    },

    "MAINTAIN": {
        "description": "The user wants to continue experiencing their current mood",
        "example": "I am happy and want something funny.",
    },

    "EXPLORE": {
        "description": "The user wants to experience a particular emotion or story feeling",
        "example": "I want to experience a nostalgic movie.",
    },

    "ESCAPE": {
        "description": "The user wants entertainment or distraction from current stress",
        "example": "I had a bad day. Help me forget everything.",
    },
}


# ============================================================
# 4. EMOTIONAL INTENSITY
# ============================================================

EMOTIONAL_INTENSITY = {

    1: {
        "label": "Very Light",
        "description": "Gentle, subtle emotional experience",
    },

    2: {
        "label": "Light",
        "description": "Mild emotional experience",
    },

    3: {
        "label": "Moderate",
        "description": "Noticeable emotional experience",
    },

    4: {
        "label": "Strong",
        "description": "Deep and powerful emotional experience",
    },

    5: {
        "label": "Very Strong",
        "description": "Extremely intense emotional experience",
    },
}


# ============================================================
# 5. ENDING PREFERENCES
# ============================================================

ENDING_PREFERENCES = {

    "happy": "The story ends positively",

    "sad": "The story ends tragically or sadly",

    "bittersweet": "The story combines happiness and sadness",

    "open": "The ending is open to interpretation",

    "hopeful": "The story ends with hope or possibility",

    "tragic": "The story ends with a tragic outcome",

    "any": "The user has no specific ending preference",
}


# ============================================================
# 6. USER INTENT CATEGORIES
# ============================================================

USER_INTENTS = [

    "movie_search",
    "emotion_based_recommendation",
    "mood_transformation",
    "story_based_recommendation",
    "genre_based_recommendation",
    "mixed_emotion_recommendation",
    "movie_details",
    "movie_comparison",
    "general_conversation",
]


# ============================================================
# 7. EMOTION ALIASES
# ============================================================

EMOTION_ALIASES = {

    # Happiness
    "happy": "happiness",
    "joyful": "happiness",
    "cheerful": "happiness",
    "fun": "happiness",
    "glad": "happiness",
    "delighted": "happiness",

    # Sadness
    "sad": "sadness",
    "depressed": "sadness",
    "emotional": "sadness",
    "unhappy": "sadness",
    "miserable": "sadness",
    "down": "sadness",

    # Heartbreak
    "heartbroken": "heartbreak",
    "breakup": "heartbreak",
    "broken heart": "heartbreak",

    # Loneliness
    "lonely": "loneliness",
    "alone": "loneliness",

    # Love
    "romantic": "love",
    "love story": "love",

    # Anger
    "angry": "anger",
    "furious": "anger",
    "revengeful": "anger",
    "mad": "anger",

    # Fear
    "scary": "fear",
    "horror": "fear",
    "frightening": "fear",
    "afraid": "fear",
    "terrified": "fear",

    # Excitement
    "thrilling": "excitement",
    "adventurous": "excitement",
    "excited": "excitement",

    # Motivation
    "inspiring": "motivation",
    "motivated": "motivation",
    "ambitious": "motivation",

    # Nostalgia
    "memories": "nostalgia",
    "nostalgic": "nostalgia",

    # Peace
    "calm": "peace",
    "peaceful": "peace",
    "relaxed": "peace",
    "relaxing": "peace",

    # Stress
    "stressed": "stress",
    "overwhelmed": "stress",
    "burned out": "stress",
    "burnt out": "stress",
    "under pressure": "stress",
    "exhausted": "stress",

    # Anxiety
    "anxious": "anxiety",
    "nervous": "anxiety",
    "worried": "anxiety",
    "uneasy": "anxiety",
    "panicked": "anxiety",

    # Boredom
    "bored": "boredom",
    "uninterested": "boredom",
    "understimulated": "boredom",

    # Confusion
    "confused": "confusion",
    "puzzled": "confusion",
    "uncertain": "confusion",

    # Frustration
    "frustrated": "frustration",
    "irritated": "frustration",
    "annoyed": "frustration",
    "fed up": "frustration",

    # Curiosity
    "curious": "curiosity",
    "inquisitive": "curiosity",

    # Hope
    "hopeful": "hope",
    "optimistic": "hope",
    "encouraged": "hope",

    # Confidence
    "confident": "confidence",
    "empowered": "confidence",
    "self assured": "confidence",

    # Guilt
    "guilty": "guilt",
    "regretful": "guilt",
    "remorseful": "guilt",

    # Jealousy
    "jealous": "jealousy",
    "envious": "jealousy",

    # Surprise
    "surprised": "surprise",
    "shocked": "surprise",
    "astonished": "surprise",

    # Disgust
    "disgusted": "disgust",
    "repulsed": "disgust",
}


# ============================================================
# 8. MOVIE SEARCH KEYWORDS
# ============================================================

EXPERIENCE_KEYWORDS = {

    "cute_romance": [
        "cute couple", "innocent love", "sweet romance",
        "adorable relationship", "light romance",
    ],

    "intense_romance": [
        "passionate love", "deep relationship",
        "intense love story", "emotional connection",
    ],

    "heartbreaking_romance": [
        "separation", "lost love", "unrequited love",
        "tragic romance", "betrayal",
    ],

    "feel_good": [
        "uplifting", "positive", "cheerful",
        "funny", "wholesome",
    ],

    "tearjerker": [
        "emotional", "heartbreaking", "tragic",
        "grief", "loss",
    ],

    "comforting": [
        "warm", "comforting", "hopeful",
        "friendship", "family",
    ],

    "healing": [
        "acceptance", "recovery", "moving forward",
        "self discovery", "personal growth",
    ],

    "nostalgic": [
        "childhood", "school", "friendship",
        "memories", "coming of age",
    ],

    "motivational": [
        "determination", "ambition", "success",
        "overcoming failure", "inspiration",
    ],

    "psychological_thriller": [
        "suspense", "psychological tension",
        "mystery", "paranoia", "mind games",
    ],

    "revenge_driven": [
        "revenge", "justice", "betrayal", "retaliation",
    ],

    "dark_comedy": [
        "dark humor", "satire", "irony", "dark situations",
    ],

    "bittersweet": [
        "mixed emotions", "happiness and sadness",
        "nostalgia", "emotional ending",
    ],

    "escapist": [
        "escapism", "fantasy", "entertainment",
        "adventure", "imaginative world",
    ],

    "inspirational": [
        "courage", "overcoming obstacles",
        "achievement", "determination",
    ],

    "relaxing": [
        "calm", "peaceful", "slow paced",
        "relaxing atmosphere", "gentle storytelling",
    ],

    "suspenseful": [
        "suspense", "tension", "anticipation",
        "unexpected twists", "edge of seat",
    ],

    "mysterious": [
        "secrets", "mystery", "investigation",
        "hidden truth", "unexpected discoveries",
    ],

    "mind_bending": [
        "complex story", "plot twists",
        "unpredictable", "psychological puzzle",
        "reality bending",
    ],

    "empowering": [
        "self confidence", "personal strength",
        "overcoming challenges", "independence",
    ],

    "wholesome": [
        "kindness", "family bonding", "friendship",
        "warm relationships", "positive storytelling",
    ],

    "tragic": [
        "tragedy", "loss", "suffering",
        "tragic ending", "emotional devastation",
    ],

    "playful": [
        "fun", "lighthearted", "playful",
        "comedy", "humorous",
    ],

    "emotionally_intense": [
        "powerful emotions", "deep emotional conflict",
        "intense drama", "emotional performance",
    ],

    "adventure": [
        "exploration", "discovery", "journey",
        "adventure", "survival",
    ],
}


# ============================================================
# 9. HELPER FUNCTIONS
# ============================================================

def get_primary_emotions():
    """
    Return all supported primary emotions.
    """

    return list(PRIMARY_EMOTIONS.keys())


def get_emotion_subcategories(emotion: str):
    """
    Return subcategories for a given emotion.
    """

    emotion = normalize_emotion(emotion)

    emotion_data = PRIMARY_EMOTIONS.get(emotion)

    if not emotion_data:
        return []

    return emotion_data["subcategories"]


def normalize_emotion(emotion: str):
    """
    Convert emotion aliases into standard emotion names.
    """

    if not emotion or not isinstance(emotion, str):
        return ""

    emotion = emotion.strip().lower()
    emotion = emotion.replace("-", " ").replace("_", " ")
    emotion = " ".join(emotion.split())

    if emotion in PRIMARY_EMOTIONS:
        return emotion

    normalized = EMOTION_ALIASES.get(emotion, emotion)

    return normalized


def normalize_experience(experience: str):
    """
    Normalize an emotional experience name.
    """

    if not experience or not isinstance(experience, str):
        return ""

    experience = experience.strip().lower()
    experience = experience.replace("-", "_").replace(" ", "_")

    return experience


def get_emotional_experience(experience: str):
    """
    Return details of a supported emotional experience.
    """

    experience = normalize_experience(experience)

    if not experience:
        return None

    return EMOTIONAL_EXPERIENCES.get(experience)


def get_experience_keywords(experience: str):
    """
    Return movie search keywords for an experience.
    """

    experience = normalize_experience(experience)

    if not experience:
        return []

    return EXPERIENCE_KEYWORDS.get(experience, [])


def get_supported_emotion_directions():
    """
    Return supported emotional recommendation directions.
    """

    return list(EMOTION_DIRECTIONS.keys())


def get_emotional_intensity_description(level: int):
    """
    Return the description of an intensity level from 1 to 5.
    """

    return EMOTIONAL_INTENSITY.get(level)


def get_supported_endings():
    """
    Return all supported ending preferences.
    """

    return list(ENDING_PREFERENCES.keys())


# ============================================================
# 10. TAXONOMY SUMMARY
# ============================================================

def get_taxonomy_summary():
    """
    Return a summary of the complete emotion taxonomy.
    """

    return {
        "primary_emotions": get_primary_emotions(),

        "emotional_experiences": list(
            EMOTIONAL_EXPERIENCES.keys()
        ),

        "emotion_directions": get_supported_emotion_directions(),

        "intensity_levels": list(
            EMOTIONAL_INTENSITY.keys()
        ),

        "ending_preferences": get_supported_endings(),

        "user_intents": USER_INTENTS,
    }
