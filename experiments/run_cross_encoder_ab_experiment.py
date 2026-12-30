"""
Standalone FeelFlix Hybrid vs Cross-Encoder A/B experiment.

Creates no changes to production code or existing experiment files.
Both ranking approaches use the same retrieved and hard-filtered candidates.
"""

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unittest.mock import patch

from app.chatbot.query_parser import parse_user_query
from app.emotion.emotion_extractor import extract_emotion_locally
from app.chatbot.recommendation_context import (
    resolve_contextual_recommendation_preferences,
)
from app.chatbot.recommendation_quality import (
    evaluate_recommendation_quality,
    rerank_recommendations_with_cross_encoder,
)
from app.services.recommendation_service import (
    get_movie_details,
    prepare_ranked_recommendations,
)
from app.services.retrieval_service import retrieve_movies_for_query
from app.services.filter_service import apply_movie_filters
from app.services.ranking_service import (
    rank_movies,
    diversify_ranked_movies,
)

logging.basicConfig(level=logging.WARNING)

OUTPUT_FILE = Path(__file__).with_name(
    "cross_encoder_ab_results.json"
)

RETRIEVAL_LIMIT = 100
TOP_K = 10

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


def run_one_experiment(sample, cross_encoder_model):
    name = sample["name"]
    user_query = sample["query"]
    context = sample["context"]

    print("\n" + "=" * 75)
    print("EXPERIMENT:", name)
    print("=" * 75)
    print("QUERY:", user_query)

    with patch(
        "app.chatbot.query_parser.extract_emotion_and_intent",
        side_effect=extract_emotion_locally,
    ):
        parsed_query = parse_user_query(
            user_message=user_query,
            conversation_context=context,
        )

    resolved_query = resolve_contextual_recommendation_preferences(
        user_message=user_query,
        parsed_query=parsed_query,
        conversation_context=context,
    )

    # Retrieve once: both ranking approaches use this same candidate pool.
    retrieval_start = time.perf_counter()
    retrieved = retrieve_movies_for_query(
        user_query=user_query,
        parsed_query=resolved_query,
        limit=RETRIEVAL_LIMIT,
    )
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

    if not isinstance(retrieved, list):
        retrieved = []

    filtered = apply_movie_filters(
        movies=retrieved,
        parsed_query=resolved_query,
    )

    if not isinstance(filtered, list):
        filtered = []

    # Run FeelFlix ranking across the full eligible pool.
    # This preserves its positive-mood and conflicting-metadata exclusions.
    hybrid_full = rank_movies(
        movies=filtered,
        parsed_query=resolved_query,
        top_k=max(1, len(filtered)),
    )

    # Version A: original hybrid ranking and original diversity.
    hybrid_top = rank_movies(
        movies=filtered,
        parsed_query=resolved_query,
        top_k=TOP_K,
    )
    hybrid_results = prepare_ranked_recommendations(
        hybrid_top,
        limit=TOP_K,
    )

    # Version B: Cross-Encoder reranking on the same eligible movies.
    cross_encoder_inputs = []

    for index, item in enumerate(hybrid_full):
        details = get_movie_details(item["movie"])
        details["_experiment_index"] = index
        cross_encoder_inputs.append(details)

    cross_start = time.perf_counter()
    reranked = rerank_recommendations_with_cross_encoder(
        recommendations=cross_encoder_inputs,
        user_query=user_query,
        model=cross_encoder_model,
    )
    cross_encoder_ms = (time.perf_counter() - cross_start) * 1000

    if (
        len(reranked) != len(cross_encoder_inputs)
        or any("cross_encoder_score" not in item for item in reranked)
    ):
        raise RuntimeError(
            "Cross-Encoder scoring failed or returned incomplete scores."
        )

    # Map the Cross-Encoder order back to the original movie objects.
    original_by_index = {
        index: item for index, item in enumerate(hybrid_full)
    }

    cross_ranked_records = []

    for item in reranked:
        original_index = item["_experiment_index"]
        original = original_by_index[original_index]

        cross_ranked_records.append({
            "movie": original["movie"],
            "score": item["cross_encoder_score"],
            "component_scores": original.get("component_scores", {}),
        })

    # Apply the same diversity policy using Cross-Encoder scores.
    cross_diversified = diversify_ranked_movies(
        cross_ranked_records,
        top_k=TOP_K,
        diversity_weight=0.05,
    )

    cross_results = prepare_ranked_recommendations(
        cross_diversified,
        limit=TOP_K,
    )

    # Preserve the raw Cross-Encoder logit for comparison.
    cross_scores_by_id = {
        item["id"]: item["cross_encoder_score"]
        for item in reranked
        if item.get("id") is not None
    }

    for movie in cross_results:
        movie["cross_encoder_score"] = cross_scores_by_id.get(
            movie.get("id")
        )

    hybrid_quality = evaluate_recommendation_quality(
        recommendations=hybrid_results,
        requested_count=TOP_K,
        parsed_query=resolved_query,
    )

    cross_quality = evaluate_recommendation_quality(
        recommendations=cross_results,
        requested_count=TOP_K,
        parsed_query=resolved_query,
    )

    def compact_results(movies):
        return [
            {
                "rank": index,
                "id": movie.get("id"),
                "title": movie.get("title"),
                "release_year": movie.get("release_year"),
                "language": movie.get("language"),
                "recommendation_score": movie.get(
                    "recommendation_score"
                ),
                "cross_encoder_score": movie.get(
                    "cross_encoder_score"
                ),
                "score_breakdown": movie.get("score_breakdown"),
                "emotional_experiences": movie.get(
                    "emotional_experiences"
                ),
                "primary_emotions": movie.get("primary_emotions"),
                "ending_type": movie.get("ending_type"),
                "is_happy_ending": movie.get("is_happy_ending"),
            }
            for index, movie in enumerate(movies, start=1)
        ]

    print("\nCANDIDATES")
    print("Retrieved:", len(retrieved))
    print("Hard-filtered:", len(filtered))
    print("Hybrid-eligible after mood exclusions:", len(hybrid_full))
    print("Retrieval time (ms):", round(retrieval_ms, 2))
    print("Cross-Encoder time (ms):", round(cross_encoder_ms, 2))

    print("\nVERSION A — FEELFLIX HYBRID")
    for movie in compact_results(hybrid_results):
        print(
            f'{movie["rank"]}. {movie["title"]} '
            f'| Hybrid: {movie["recommendation_score"]}'
        )

    print("\nVERSION B — CROSS-ENCODER")
    for movie in compact_results(cross_results):
        print(
            f'{movie["rank"]}. {movie["title"]} '
            f'| CE logit: {movie["cross_encoder_score"]}'
        )

    return {
        "experiment": name,
        "query": user_query,
        "parsed_preferences": resolved_query,
        "total_retrieved": len(retrieved),
        "total_hard_filtered": len(filtered),
        "total_hybrid_eligible": len(hybrid_full),
        "retrieval_time_ms": retrieval_ms,
        "cross_encoder_time_ms": cross_encoder_ms,
        "hybrid": {
            "recommendations": compact_results(hybrid_results),
            "quality": hybrid_quality,
        },
        "cross_encoder": {
            "recommendations": compact_results(cross_results),
            "quality": cross_quality,
        },
    }


def main():
    from app.chatbot.recommendation_quality import (
        _get_cross_encoder_model,
    )

    print("Loading Cross-Encoder model...")
    model = _get_cross_encoder_model()
    print("Cross-Encoder model loaded.")

    results = []

    for sample in SAMPLE_QUERIES:
        try:
            results.append(run_one_experiment(sample, model))
        except Exception as exc:
            logging.exception(
                "Experiment failed: %s",
                sample["name"],
            )
            results.append({
                "experiment": sample["name"],
                "query": sample["query"],
                "error": str(exc),
            })

    OUTPUT_FILE.write_text(
        json.dumps(results, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("A/B EXPERIMENT COMPLETED")
    print("Results:", OUTPUT_FILE)
    print("=" * 75)


if __name__ == "__main__":
    main()
