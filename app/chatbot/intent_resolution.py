"""Deterministic intent helpers for conversational movie requests."""

import re


CONTEXTUAL_RECOMMENDATION_PATTERNS = (
    r"\bbased on our conversation\b",
    r"\bbased on (?:our|this) (?:chat|discussion)\b",
    r"\bbased on what (?:we|i) (?:discussed|talked about)\b",
    r"\bbased on my (?:preferences|taste|interests)\b",
    r"\bfrom our conversation\b",
    r"\bconsidering (?:our conversation|our discussion|what we discussed|everything we discussed)\b",
    r"\baccording to my (?:preferences|taste)\b",
    r"\byou think i(?:'d| would) enjoy\b",
    r"\byou think i(?:'d| would) like\b",
    r"\bwhat should i watch based on my (?:taste|preferences)\b",
    r"\bpick something i would enjoy\b",
    r"\bi would enjoy\b",
    r"\bsimilar to the (?:ones|movies) we discussed\b",
    r"\bmore like these\b",
)

RECOMMENDATION_ACTION_PATTERN = re.compile(
    r"\b(?:recommend|suggest|pick|choose|find|give me|"
    r"show me|list|watch)\b",
    re.IGNORECASE,
)


def is_contextual_recommendation_request(user_message):
    """Identify requests for recommendations based on prior conversation."""
    if not isinstance(user_message, str):
        return False

    message = user_message.strip()

    if not message:
        return False

    has_context_reference = any(
        re.search(pattern, message, re.IGNORECASE)
        for pattern in CONTEXTUAL_RECOMMENDATION_PATTERNS
    )

    has_recommendation_action = bool(
        RECOMMENDATION_ACTION_PATTERN.search(message)
    )

    return has_context_reference and has_recommendation_action
