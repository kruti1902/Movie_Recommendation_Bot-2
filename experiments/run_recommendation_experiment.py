"""
Standalone FeelFlix recommendation experiment.

Does not modify or connect experimental helpers to the production
chatbot pipeline.
"""

import json
import logging
import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.chatbot.query_parser import parse_user_query
from app.emotion.emotion_extractor import extract_emotion_locally
from app.chatbot.intent_resolution import (
    is_contextual_recommendation_request,
)
from app.chatbot.recommendation_context import (
    resolve_contextual_recommendation_preferences,
)
from app.chatbot.recommendation_quality import (
    evaluate_recommendation_quality,
)
from app.services.recommendation_service import get_recommendations


logging.basicConfig(level=logging.WARNING)

OUTPUT_FILE = Path(__file__).with_name(
    "recommendation_experiment_results.json"
)

SAMPLE_QUERIES = [
    {
        "name": "Comforting Bollywood",
        "query": (
            "I've had an exhausting week. Recommend 10 lighthearted "
            "Bollywood movies that will make me feel better."
        ),
        "context": None,
    },
    {
        "name": "Explicit filters",
        "query": (
            "Recommend 10 Hindi movies released after 2015, "
            "rated above 7, with happy endings."
        ),
        "context": None,
    },
    {
        "name": "Story similarity",
        "query": (
            "I loved Dangal. Suggest movies with similar emotional "
            "depth, family relationships and inspiring stories, "
            "but not necessarily sports movies."
        ),
        "context": None,
    },
    {
        "name": "Thriller constraints",
        "query": (
            "I want an intense psychological thriller with "
            "unexpected twists, a gripping story and minimal violence."
        ),
        "context": None,
    },
    {
        "name": "Romantic comedy",
        "query": (
            "I don't want thrillers anymore. Suggest romantic "
            "comedy movies with happy endings."
        ),
        "context": None,
    },
    {
        "name": "Contextual recommendation",
        "query": (
            "Based on our conversation, suggest three movies "
            "you think I would enjoy."
        ),
        "context": {
            "preferences": {
                "language": ["Hindi"],
                "genres": ["Drama", "Comedy"],
                "desired_experiences": ["feel_good", "inspiring"],
                "ending_preference": "happy",
            }
        },
    },
]


def run_experiment():
    all_results = []

    for index, sample in enumerate(SAMPLE_QUERIES, start=1):
        name = sample["name"]
        user_query = sample["query"]
        conversation_context = sample["context"]

        print("\n" + "=" * 75)
        print(f"EXPERIMENT {index}: {name}")
        print("=" * 75)
        print("QUERY:", user_query)

        try:
            # Experiment-only: bypass Gemini and use deterministic
            # local extraction. Production code remains untouched.
            with patch(
                "app.chatbot.query_parser.extract_emotion_and_intent",
                side_effect=extract_emotion_locally,
            ):
                parsed_query = parse_user_query(
                    user_message=user_query,
                    conversation_context=conversation_context,
                )

            contextual_request = (
                is_contextual_recommendation_request(user_query)
            )

            resolved_query = resolve_contextual_recommendation_preferences(
                user_message=user_query,
                parsed_query=parsed_query,
                conversation_context=conversation_context,
            )

            print("\nPARSER DIAGNOSTICS:")
            for field in (
                "intent",
                "request_type",
                "movie_title_query",
                "movie_titles",
                "story_preferences",
                "genres",
            ):
                print(f"{field}: {parsed_query.get(field)}")

            print("Contextual request:", contextual_request)

            result = get_recommendations(
                user_query=user_query,
                parsed_query=resolved_query,
                limit=10 if index != 6 else 3,
                retrieval_limit=100,
            )

            recommendations = result.get("recommendations", [])

            quality = evaluate_recommendation_quality(
                recommendations=recommendations,
                requested_count=10 if index != 6 else 3,
                parsed_query=resolved_query,
            )

            print("\nRetrieved:", result.get("total_retrieved"))
            print("Filtered:", result.get("total_filtered"))
            print("Recommended:", result.get("total_recommended"))

            print("\nMOVIE RESULTS:")

            for rank, movie in enumerate(recommendations, start=1):
                print(
                    f"{rank}. {movie.get('title')} "
                    f"({movie.get('release_year')})"
                )
                print(
                    "   Score:",
                    movie.get("recommendation_score"),
                )
                print(
                    "   Breakdown:",
                    movie.get("score_breakdown"),
                )

            print("\nQUALITY DIAGNOSTICS:")
            print(json.dumps(quality, indent=2, default=str))

            all_results.append({
                "experiment": name,
                "query": user_query,
                "parsed_intent": parsed_query.get("intent"),
                "request_type": parsed_query.get("request_type"),
                "contextual_request": contextual_request,
                "parsed_preferences": resolved_query,
                "total_retrieved": result.get("total_retrieved"),
                "total_filtered": result.get("total_filtered"),
                "total_recommended": result.get("total_recommended"),
                "recommendations": recommendations,
                "quality_diagnostics": quality,
            })

        except Exception as exc:
            logging.exception("Experiment failed: %s", name)
            all_results.append({
                "experiment": name,
                "query": user_query,
                "error": str(exc),
            })

    OUTPUT_FILE.write_text(
        json.dumps(all_results, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETED")
    print("Results saved to:", OUTPUT_FILE)
    print("=" * 75)


if __name__ == "__main__":
    run_experiment()
