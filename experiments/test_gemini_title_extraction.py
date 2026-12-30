import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.emotion.emotion_extractor import extract_emotion_and_intent

logging.basicConfig(level=logging.INFO)

query = (
    "I loved Dangal. Suggest movies with similar emotional depth, "
    "family relationships and inspiring stories, but not necessarily "
    "sports movies."
)

print("\nTesting production Gemini extraction...")
print("Query:", query)

result = extract_emotion_and_intent(
    user_message=query,
    conversation_context=None,
)

fields = [
    "intent",
    "movie_title_query",
    "movie_titles",
    "genres",
    "story_preferences",
    "desired_emotions",
    "desired_experiences",
    "avoid",
    "confidence",
]

print("\nEXTRACTION RESULT")
print(json.dumps(
    {field: result.get(field) for field in fields},
    indent=2,
    ensure_ascii=False,
))
