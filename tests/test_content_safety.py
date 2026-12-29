import pytest

from app.services.content_safety_service import (
    CONTENT_SAFETY_CATEGORIES,
    validate_category_metadata,
    validate_content_safety_metadata,
)


VALID_PRESENT = {
    "status": "present",
    "evidence": "Physical violence described in the reviewed synopsis.",
    "source": "movie_synopsis",
    "review_method": "human_review",
    "reviewer": "reviewer_1",
    "reviewed_at": "2026-12-28T10:00:00Z",
}

VALID_ABSENT = {
    "status": "reviewed_absent",
    "evidence": None,
    "source": "full_movie_review",
    "review_method": "human_review",
    "reviewer": "reviewer_1",
    "reviewed_at": "2026-12-28T10:00:00Z",
}

VALID_UNKNOWN = {
    "status": "unknown",
    "evidence": None,
    "source": None,
    "review_method": None,
    "reviewer": None,
    "reviewed_at": None,
}


def test_all_eight_categories_are_supported():
    assert len(CONTENT_SAFETY_CATEGORIES) == 8


@pytest.mark.parametrize(
    "metadata",
    [VALID_PRESENT, VALID_ABSENT, VALID_UNKNOWN],
)
def test_valid_category_metadata(metadata):
    assert validate_category_metadata("violence", metadata) == []


def test_unsupported_category_is_rejected():
    errors = validate_category_metadata("horror", VALID_PRESENT)

    assert errors == ["Unsupported content-safety category."]


def test_non_dictionary_metadata_is_rejected():
    errors = validate_category_metadata("violence", [])

    assert errors == ["Category metadata must be a dictionary."]


def test_invalid_status_is_rejected():
    metadata = {**VALID_PRESENT, "status": "maybe"}

    errors = validate_category_metadata("violence", metadata)

    assert "Invalid or missing status." in errors


def test_present_requires_evidence():
    metadata = {**VALID_PRESENT, "evidence": "  "}

    errors = validate_category_metadata("violence", metadata)

    assert "Present status requires supporting evidence." in errors


def test_reviewed_absent_requires_reviewer():
    metadata = {**VALID_ABSENT, "reviewer": None}

    errors = validate_category_metadata("violence", metadata)

    assert "A reviewer identifier is required." in errors


def test_reviewed_absent_requires_review_method():
    metadata = {**VALID_ABSENT, "review_method": "ai_only"}

    errors = validate_category_metadata("violence", metadata)

    assert "A valid human review method is required." in errors


def test_review_timestamp_must_include_timezone():
    metadata = {
        **VALID_PRESENT,
        "reviewed_at": "2026-12-28T10:00:00",
    }

    errors = validate_category_metadata("violence", metadata)

    assert "Review timestamp must include a timezone." in errors


def test_invalid_review_timestamp_is_rejected():
    metadata = {**VALID_PRESENT, "reviewed_at": "not-a-date"}

    errors = validate_category_metadata("violence", metadata)

    assert "Invalid review timestamp." in errors


def test_unknown_cannot_claim_completed_human_review():
    metadata = {
        **VALID_UNKNOWN,
        "review_method": "human_review",
    }

    errors = validate_category_metadata("violence", metadata)

    assert (
        "Unknown status cannot contain completed-review information: review_method."
        in errors
    )


def test_complete_metadata_accepts_missing_categories():
    metadata = {
        "violence": VALID_PRESENT,
        "self_harm": VALID_UNKNOWN,
    }

    assert validate_content_safety_metadata(metadata) == []


def test_complete_metadata_rejects_invalid_category():
    metadata = {"horror": VALID_PRESENT}

    errors = validate_content_safety_metadata(metadata)

    assert any("Unsupported content-safety category" in error for error in errors)


def test_complete_metadata_rejects_non_dictionary():
    errors = validate_content_safety_metadata(None)

    assert errors == ["Content-safety metadata must be a dictionary."]


def test_validation_does_not_modify_input():
    metadata = {
        "violence": dict(VALID_PRESENT),
    }
    original = {
        "violence": dict(VALID_PRESENT),
    }

    validate_content_safety_metadata(metadata)

    assert metadata == original


def test_present_requires_source():
    metadata = {**VALID_PRESENT, "source": None}

    errors = validate_category_metadata("violence", metadata)

    assert "A non-empty source is required." in errors


def test_reviewed_absent_requires_source():
    metadata = {**VALID_ABSENT, "source": "  "}

    errors = validate_category_metadata("violence", metadata)

    assert "A non-empty source is required." in errors


def test_unknown_rejects_completed_review_information():
    metadata = {
        **VALID_UNKNOWN,
        "reviewer": "reviewer_1",
    }

    errors = validate_category_metadata("violence", metadata)

    assert any(
        "Unknown status cannot contain completed-review information"
        in error
        for error in errors
    )


def test_unknown_accepts_empty_history():
    metadata = {
        **VALID_UNKNOWN,
        "history": [],
    }

    assert validate_category_metadata("violence", metadata) == []


def test_history_must_be_a_list():
    metadata = {
        **VALID_PRESENT,
        "history": {},
    }

    errors = validate_category_metadata("violence", metadata)

    assert "Review history must be a list." in errors


def test_history_rejects_invalid_review_record():
    metadata = {
        **VALID_PRESENT,
        "history": [{"status": "unknown"}],
    }

    errors = validate_category_metadata("violence", metadata)

    assert any(
        "History must contain completed review records."
        in error
        for error in errors
    )


def test_history_accepts_valid_previous_review():
    previous_review = {
        **VALID_ABSENT,
        "status": "reviewed_absent",
    }
    metadata = {
        **VALID_PRESENT,
        "history": [previous_review],
    }

    assert validate_category_metadata("violence", metadata) == []


def test_non_string_category_is_rejected():
    errors = validate_category_metadata([], VALID_PRESENT)
    assert errors == ["Unsupported content-safety category."]


def test_non_string_status_is_rejected():
    metadata = {**VALID_PRESENT, "status": []}
    errors = validate_category_metadata("violence", metadata)
    assert "Invalid or missing status." in errors


def test_non_string_review_method_is_rejected():
    metadata = {**VALID_PRESENT, "review_method": []}
    errors = validate_category_metadata("violence", metadata)
    assert "A valid human review method is required." in errors


def test_nested_review_history_is_rejected():
    previous_review = {
        **VALID_ABSENT,
        "history": [],
    }
    metadata = {
        **VALID_PRESENT,
        "history": [previous_review],
    }

    errors = validate_category_metadata("violence", metadata)
    assert any("Nested review history" in error for error in errors)


def test_history_rejects_non_string_status():
    metadata = {
        **VALID_PRESENT,
        "history": [{"status": []}],
    }

    errors = validate_category_metadata("violence", metadata)

    assert any(
        "History must contain completed review records." in error
        for error in errors
    )


def test_unexpected_category_metadata_field_is_rejected():
    metadata = {
        **VALID_PRESENT,
        "unverified_safe": True,
    }

    errors = validate_category_metadata("violence", metadata)

    assert any("Unexpected metadata field" in error for error in errors)


def test_future_review_timestamp_is_rejected():
    metadata = {
        **VALID_PRESENT,
        "reviewed_at": "2099-12-28T10:00:00Z",
    }

    errors = validate_category_metadata("violence", metadata)

    assert "Review timestamp cannot be in the future." in errors

def test_unknown_rejects_empty_review_information():
    metadata = {
        **VALID_UNKNOWN,
        "reviewer": "",
    }

    errors = validate_category_metadata("violence", metadata)

    assert any(
        "Unknown status cannot contain completed-review information: reviewer."
        in error
        for error in errors
    )

