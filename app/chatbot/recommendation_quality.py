"""Non-invasive diagnostics for FeelFlix recommendation quality."""

import math

RELEVANCE_COMPONENTS = (
    "experience",
    "emotion",
    "similarity",
    "genre",
    "ending",
    "intensity",
    "rating",
    "popularity",
    "story",
)

METADATA_GROUPS = {
    "emotional": (
        "emotional_experiences",
        "primary_emotions",
        "secondary_emotions",
    ),
    "ending": (
        "ending_type",
        "is_happy_ending",
    ),
    "story": (
        "themes",
        "keywords",
        "storyline",
    ),
}


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) and 0 <= result <= 1 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _has_metadata(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def evaluate_recommendation_quality(
    recommendations,
    requested_count=None,
    parsed_query=None,
):
    """Diagnose recommendation quality without modifying results."""

    recommendations = (
        recommendations if isinstance(recommendations, list) else []
    )
    preferences = parsed_query if isinstance(parsed_query, dict) else {}

    titles = []
    duplicate_titles = []
    component_values = {key: [] for key in RELEVANCE_COMPONENTS}

    metadata_missing = {
        group: []
        for group in METADATA_GROUPS
    }

    for item in recommendations:
        if not isinstance(item, dict):
            continue

        title = item.get("title")
        normalized = str(title).strip().casefold() if title else ""

        if normalized:
            if normalized in titles:
                duplicate_titles.append(str(title))
            titles.append(normalized)

        for group, fields in METADATA_GROUPS.items():
            if not any(_has_metadata(item.get(field)) for field in fields):
                metadata_missing[group].append(str(title))

        scores = item.get("component_scores")
        if not isinstance(scores, dict):
            scores = item.get("score_breakdown")

        if isinstance(scores, dict):
            for component in RELEVANCE_COMPONENTS:
                value = _number(scores.get(component))
                if value is not None:
                    component_values[component].append(value)

    averages = {
        component: round(sum(values) / len(values), 4)
        for component, values in component_values.items()
        if values
    }

    requested = (
        requested_count
        if isinstance(requested_count, int)
        and not isinstance(requested_count, bool)
        and requested_count > 0
        else None
    )

    result_count = len(recommendations)
    valid_movie_count = sum(
        isinstance(item, dict) for item in recommendations
    )
    warnings = []

    if requested is not None and result_count < requested:
        warnings.append("fewer_results_than_requested")

    if duplicate_titles:
        warnings.append("duplicate_titles")

    active_components = []

    if preferences.get("genres"):
        active_components.append("genre")
    if preferences.get("story_preferences"):
        active_components.append("story")
    if preferences.get("desired_emotions"):
        active_components.append("emotion")
    if preferences.get("desired_experiences"):
        active_components.append("experience")
    if preferences.get("ending_preference") not in (None, "", "any"):
        active_components.append("ending")
    if preferences.get("intensity") is not None:
        active_components.append("intensity")

    weak_components = [
        component
        for component in active_components
        if component in averages and averages[component] < 0.4
    ]

    neutral_components = [
        component
        for component in active_components
        if component in averages and averages[component] == 0.5
    ]

    if weak_components:
        warnings.append("weak_preference_relevance")

    if neutral_components:
        warnings.append("neutral_preference_scores")

    relevant_metadata = []

    if preferences.get("desired_experiences") or preferences.get("desired_emotions"):
        relevant_metadata.append("emotional")

    if preferences.get("ending_preference") not in (None, "", "any"):
        relevant_metadata.append("ending")


    for group in relevant_metadata:
        if metadata_missing[group]:
            warnings.append(f"missing_{group}_metadata")

    metadata_coverage = {
        group: round(
            (valid_movie_count - len(missing_titles)) / valid_movie_count, 4
        ) if valid_movie_count else 0.0
        for group, missing_titles in metadata_missing.items()
    }

    return {
        "result_count": result_count,
        "requested_count": requested,
        "average_component_scores": averages,
        "weak_components": weak_components,
        "neutral_components": neutral_components,
        "metadata_coverage": metadata_coverage,
        "missing_metadata_movies": metadata_missing,
        "duplicate_titles": duplicate_titles,
        "warnings": warnings,
        "is_complete": requested is None or result_count >= requested,
    }



_CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cross_encoder_model = None


def _get_cross_encoder_model():
    """Load the reranking model only when first needed."""
    global _cross_encoder_model

    if _cross_encoder_model is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder_model = CrossEncoder(_CROSS_ENCODER_MODEL_NAME)

    return _cross_encoder_model


def _movie_relevance_text(movie):
    """Build a descriptive text representation of a movie."""
    fields = (
        "title",
        "overview",
        "description",
        "storyline",
        "genres",
        "themes",
        "keywords",
        "emotional_experiences",
        "primary_emotions",
        "secondary_emotions",
        "ending_type",
    )

    parts = []

    for field in fields:
        value = movie.get(field)

        if value is None:
            continue

        if isinstance(value, dict):
            value = " ".join(str(v) for v in value.values())
        elif isinstance(value, (list, tuple, set)):
            value = " ".join(str(v) for v in value)
        else:
            value = str(value)

        if value.strip():
            parts.append(f"{field}: {value.strip()}")

    return " | ".join(parts)


def rerank_recommendations_with_cross_encoder(
    recommendations,
    user_query,
    model=None,
):
    """
    Rerank movie candidates using Cross-Encoder relevance scores.

    This is an optional reranking helper. It does not enforce hard
    constraints such as language, year, rating or content safety.
    """
    if not isinstance(recommendations, list) or not recommendations:
        return recommendations if isinstance(recommendations, list) else []

    if not isinstance(user_query, str) or not user_query.strip():
        return recommendations

    valid_items = [
        (index, item)
        for index, item in enumerate(recommendations)
        if isinstance(item, dict)
    ]

    if not valid_items:
        return recommendations

    try:
        active_model = model if model is not None else _get_cross_encoder_model()

        pairs = [
            [user_query.strip(), _movie_relevance_text(item)]
            for _, item in valid_items
        ]

        scores = active_model.predict(pairs)

        if len(scores) != len(valid_items):
            return recommendations

        ranked = []

        for (original_index, item), score in zip(valid_items, scores):
            numeric_score = float(score)

            if not (-float("inf") < numeric_score < float("inf")):
                return recommendations

            updated_item = dict(item)
            updated_item["cross_encoder_score"] = numeric_score

            ranked.append((numeric_score, original_index, updated_item))

        ranked.sort(key=lambda entry: (-entry[0], entry[1]))

        ranked_items = [entry[2] for entry in ranked]
        valid_positions = {index for index, _ in valid_items}

        result = []
        ranked_iterator = iter(ranked_items)

        for index, item in enumerate(recommendations):
            if index in valid_positions:
                result.append(next(ranked_iterator))
            else:
                result.append(item)

        return result

    except Exception:
        return recommendations
