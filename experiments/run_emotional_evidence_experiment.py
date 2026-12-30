"""
Isolated FeelFlix emotional-evidence ranking experiment.

Compares:
A. Existing production ranking.
B. Conservative missing-emotional-evidence scoring.
C. Evidence-aware scoring that distinguishes matches, mismatches,
   and unknown metadata.

Does not modify production code, database records, or existing results.
"""

import json
import logging
import sys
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
from app.services.retrieval_service import retrieve_movies_for_query
from app.services.filter_service import apply_movie_filters
from app.services.ranking_service import (
    rank_movies,
    calculate_movie_score,
    calculate_experience_score,
    calculate_emotion_score,
    get_preferences,
    get_desired_experiences,
    get_desired_emotions,
    get_current_emotions,
    get_movie_list,
    is_positive_mood_change_request,
    diversify_ranked_movies,
)
from app.services.recommendation_service import (
    prepare_ranked_recommendations,
)

logging.basicConfig(level=logging.WARNING)

OUTPUT_FILE = Path(__file__).with_name(
    "emotional_evidence_experiment_results.json"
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


def emotional_evidence(movie, preferences):
    """Return emotional evidence state without changing movie data."""

    desired_experiences = get_desired_experiences(preferences)
    desired_emotions = get_desired_emotions(preferences)

    experience_tags = set(
        get_movie_list(movie, "emotional_experiences")
    )
    emotion_tags = set(
        get_movie_list(movie, "primary_emotions")
        + get_movie_list(movie, "secondary_emotions")
    )

    experience_known = bool(experience_tags)
    emotion_known = bool(emotion_tags)

    experience_score = calculate_experience_score(
        movie, preferences
    )
    emotion_score = calculate_emotion_score(
        movie, preferences
    )

    experience_state = (
        "unknown"
        if desired_experiences and not experience_known
        else "match"
        if desired_experiences and experience_score >= 0.75
        else "partial"
        if desired_experiences and experience_score > 0.5
        else "mismatch"
        if desired_experiences and experience_score < 0.5
        else "neutral"
    )

    emotion_state = (
        "unknown"
        if desired_emotions and not emotion_known
        else "match"
        if desired_emotions and emotion_score >= 0.75
        else "partial"
        if desired_emotions and emotion_score > 0.5
        else "mismatch"
        if desired_emotions and emotion_score < 0.5
        else "neutral"
    )

    return {
        "experience_known": experience_known,
        "emotion_known": emotion_known,
        "experience_state": experience_state,
        "emotion_state": emotion_state,
        "experience_score": experience_score,
        "emotion_score": emotion_score,
        "experience_tags": sorted(experience_tags),
        "emotion_tags": sorted(emotion_tags),
    }


def score_variant(movie, preferences, variant):
    """Calculate experimental scores without modifying production code."""

    production = calculate_movie_score(
        movie,
        parsed_query=preferences,
    )

    scores = dict(production["component_scores"])
    weights = {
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

    evidence = emotional_evidence(movie, preferences)

    desired_experiences = get_desired_experiences(preferences)
    desired_emotions = (
        get_desired_emotions(preferences)
        or get_current_emotions(preferences)
    )

    active = dict(weights)

    if not desired_experiences:
        active.pop("experience", None)

    if not desired_emotions:
        active.pop("emotion", None)

    # Preserve the production active-weight rules.
    if not preferences.get("genres"):
        active.pop("genre", None)

    if preferences.get("ending_preference") in (
        None, "", "any"
    ):
        active.pop("ending", None)

    if preferences.get("intensity") is None:
        active.pop("intensity", None)

    if not preferences.get("story_preferences"):
        active.pop("story", None)

    if variant == "current":
        return production["final_score"], evidence

    # Unknown metadata receives a conservative score in B.
    # This applies only to active requested emotional components.
    if variant == "conservative":
        if desired_experiences and not evidence["experience_known"]:
            scores["experience"] = 0.20

        if desired_emotions and not evidence["emotion_known"]:
            scores["emotion"] = 0.20

    # C keeps unknown evidence distinct from confirmed mismatches.
    # Unknown components are excluded from normalization instead of
    # being treated as matches or automatically penalized.
    elif variant == "evidence_aware":
        if desired_experiences and not evidence["experience_known"]:
            active.pop("experience", None)

        if desired_emotions and not evidence["emotion_known"]:
            active.pop("emotion", None)

    total_weight = sum(active.values())

    score = (
        sum(scores[key] * weight for key, weight in active.items())
        / total_weight
        if total_weight
        else 0.0
    )

    # Keep existing positive mood-change conflict protection.
    if is_positive_mood_change_request(preferences):
        actual_experiences = set(
            get_movie_list(movie, "emotional_experiences")
        )

        if variant == "conservative":
            evidence_count = (
                int(evidence["experience_known"])
                + int(evidence["emotion_known"])
            )

            if desired_experiences or desired_emotions:
                if evidence_count == 0:
                    score = min(score, 0.30)
                elif evidence_count == 1:
                    score = min(score, 0.45)

        if variant == "evidence_aware":
            if (
                evidence["experience_state"] == "mismatch"
                and evidence["emotion_state"] == "mismatch"
            ):
                score *= 0.75

    return round(score, 4), evidence


def rank_variant(candidates, preferences, variant):
    """Rank the same eligible movies using one scoring strategy."""

    records = []

    for index, original in enumerate(candidates):
        score, evidence = score_variant(
            original["movie"],
            preferences,
            variant,
        )

        records.append({
            "movie": original["movie"],
            "score": score,
            "component_scores": original.get(
                "component_scores", {}
            ),
            "_original_index": index,
            "_evidence": evidence,
        })

    records.sort(
        key=lambda item: (
            -item["score"],
            item["_original_index"],
        )
    )

    # Use existing diversity policy on the experimental score.
    diversified = diversify_ranked_movies(
        records,
        top_k=TOP_K,
        diversity_weight=0.05,
    )

    return diversified


def compact_results(records):
    """Create JSON-safe result records."""

    output = []

    for rank, record in enumerate(records, start=1):
        movie = record["movie"]

        evidence = record.get("_evidence", {})

        output.append({
            "rank": rank,
            "id": getattr(movie, "id", None),
            "title": getattr(movie, "title", None),
            "release_year": getattr(movie, "release_year", None),
            "score": record["score"],
            "experience_state": evidence.get(
                "experience_state"
            ),
            "emotion_state": evidence.get(
                "emotion_state"
            ),
            "experience_tags": evidence.get(
                "experience_tags"
            ),
            "emotion_tags": evidence.get(
                "emotion_tags"
            ),
        })

    return output


def run_one(sample):
    name = sample["name"]
    user_query = sample["query"]
    context = sample["context"]

    print("\n" + "=" * 75)
    print("EXPERIMENT:", name)
    print("=" * 75)

    with patch(
        "app.chatbot.query_parser.extract_emotion_and_intent",
        side_effect=extract_emotion_locally,
    ):
        parsed = parse_user_query(
            user_message=user_query,
            conversation_context=context,
        )

    preferences = resolve_contextual_recommendation_preferences(
        user_message=user_query,
        parsed_query=parsed,
        conversation_context=context,
    )

    retrieved = retrieve_movies_for_query(
        user_query=user_query,
        parsed_query=preferences,
        limit=RETRIEVAL_LIMIT,
    )

    if not isinstance(retrieved, list):
        retrieved = []

    filtered = apply_movie_filters(
        movies=retrieved,
        parsed_query=preferences,
    )

    if not isinstance(filtered, list):
        filtered = []

    # Existing ranking is used only to preserve its mood-conflict
    # eligibility decisions. All variants receive this same pool.
    eligible = rank_movies(
        movies=filtered,
        parsed_query=preferences,
        top_k=max(1, len(filtered)),
    )

    variants = {}

    for variant in (
        "current",
        "conservative",
        "evidence_aware",
    ):
        ranked = rank_variant(
            eligible,
            preferences,
            variant,
        )

        variants[variant] = compact_results(ranked)

        print("\n", variant.upper())
        for item in variants[variant]:
            print(
                f'{item["rank"]}. {item["title"]} '
                f'| score={item["score"]} '
                f'| experience={item["experience_state"]} '
                f'| emotion={item["emotion_state"]}'
            )

    return {
        "experiment": name,
        "query": user_query,
        "parsed_preferences": preferences,
        "retrieved_count": len(retrieved),
        "filtered_count": len(filtered),
        "eligible_count": len(eligible),
        "variants": variants,
    }


def main():
    results = []

    for sample in SAMPLE_QUERIES:
        try:
            results.append(run_one(sample))
        except Exception as exc:
            logging.exception(
                "Experiment failed: %s",
                sample["name"],
            )
            results.append({
                "experiment": sample["name"],
                "error": str(exc),
            })

    OUTPUT_FILE.write_text(
        json.dumps(results, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("EMOTIONAL EVIDENCE EXPERIMENT COMPLETED")
    print("Results:", OUTPUT_FILE)
    print("=" * 75)


if __name__ == "__main__":
    main()
