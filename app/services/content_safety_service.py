"""
FeelFlix - Content Safety Metadata Validation

Validates content-warning metadata independently
from emotional metadata and movie recommendations.
"""

from datetime import datetime, timezone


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

VALID_STATUSES = {"present", "reviewed_absent", "unknown"}

VALID_REVIEW_METHODS = {
    "human_review",
    "ai_assisted_human_review",
}

REVIEW_FIELDS = {
    "evidence",
    "source",
    "review_method",
    "reviewer",
    "reviewed_at",
}


def _validate_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return "A review timestamp is required."

    try:
        timestamp = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        return "Invalid review timestamp."

    if timestamp.tzinfo is None:
        return "Review timestamp must include a timezone."

    if timestamp > datetime.now(timezone.utc):
        return "Review timestamp cannot be in the future."

    return None


def _validate_review_record(metadata, require_evidence):
    errors = []

    if require_evidence:
        evidence = metadata.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            errors.append(
                "Present status requires supporting evidence."
            )

    source = metadata.get("source")
    if not isinstance(source, str) or not source.strip():
        errors.append("A non-empty source is required.")

    review_method = metadata.get("review_method")
    if not isinstance(review_method, str) or review_method not in VALID_REVIEW_METHODS:
        errors.append("A valid human review method is required.")

    reviewer = metadata.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        errors.append("A reviewer identifier is required.")

    timestamp_error = _validate_timestamp(
        metadata.get("reviewed_at")
    )
    if timestamp_error:
        errors.append(timestamp_error)

    return errors


def _validate_history(history):
    errors = []

    if not isinstance(history, list):
        return ["Review history must be a list."]

    for index, record in enumerate(history):
        prefix = f"History entry {index}: "

        if not isinstance(record, dict):
            errors.append(prefix + "Review record must be a dictionary.")
            continue

        if "history" in record:
            errors.append(prefix + "Nested review history is not allowed.")
            continue

        status = record.get("status")

        if not isinstance(status, str) or status not in {"present", "reviewed_absent"}:
            errors.append(
                prefix + "History must contain completed review records."
            )
            continue

        for error in _validate_review_record(
            record,
            require_evidence=(status == "present"),
        ):
            errors.append(prefix + error)

    return errors


def validate_category_metadata(category, metadata):
    """
    Validate metadata for one content-safety category.

    Returns a list of validation errors.
    An empty list means the entry is valid.
    """

    if not isinstance(category, str) or category not in CONTENT_SAFETY_CATEGORIES:
        return ["Unsupported content-safety category."]

    if not isinstance(metadata, dict):
        return ["Category metadata must be a dictionary."]

    allowed_fields = REVIEW_FIELDS | {"status", "history"}
    unexpected_fields = set(metadata) - allowed_fields
    if unexpected_fields:
        return [
            f"Unexpected metadata field: {field}."
            for field in sorted(unexpected_fields, key=str)
        ]

    status = metadata.get("status")

    if not isinstance(status, str) or status not in VALID_STATUSES:
        return ["Invalid or missing status."]

    errors = []

    if status in {"present", "reviewed_absent"}:
        errors.extend(
            _validate_review_record(
                metadata,
                require_evidence=(status == "present"),
            )
        )

    if status == "unknown":
        for field in REVIEW_FIELDS:
            value = metadata.get(field)
            if value is not None:
                errors.append(
                    "Unknown status cannot contain completed-review "
                    f"information: {field}."
                )

    if "history" in metadata:
        errors.extend(
            _validate_history(metadata["history"])
        )

    return errors


def validate_content_safety_metadata(metadata):
    """
    Validate the complete content-safety metadata dictionary.

    Missing categories remain unknown.
    This function does not modify the supplied dictionary.
    """

    if not isinstance(metadata, dict):
        return ["Content-safety metadata must be a dictionary."]

    errors = []

    for category, category_metadata in metadata.items():
        category_errors = validate_category_metadata(
            category,
            category_metadata,
        )

        errors.extend(
            f"{category}: {error}"
            for error in category_errors
        )

    return errors
