from app.services.enrichment.soundtrack_quality import (
    filter_soundtrack_recordings,
)


def test_removes_generic_soundtrack_entries():
    recordings = [
        {"title": "Soundtrack", "artists": ["Artist A"]},
        {"title": "Original Soundtrack", "artists": ["Artist B"]},
        {"title": "Suraj Hua Maddham", "artists": ["Sonu Nigam"]},
    ]

    results = filter_soundtrack_recordings(recordings)

    assert [item["title"] for item in results] == ["Suraj Hua Maddham"]


def test_removes_duplicate_title_and_artist():
    recordings = [
        {"title": "Say Shava Shava", "artists": ["Udit Narayan"]},
        {"title": 'Say "Shava Shava"', "artists": ["Udit Narayan"]},
    ]

    results = filter_soundtrack_recordings(recordings)

    assert len(results) == 1


def test_preserves_different_versions_and_artists():
    recordings = [
        {"title": "Kabhi Khushi Kabhie Gham", "artists": ["Lata Mangeshkar"]},
        {"title": "Kabhi Khushi Kabhie Gham (Sad Version)", "artists": ["Sonu Nigam"]},
        {"title": "Kabhi Khushi Kabhie Gham", "artists": ["Shahrukh Khan"]},
    ]

    results = filter_soundtrack_recordings(recordings)

    assert len(results) == 3


def test_preserves_recording_metadata():
    recording = {
        "recording_id": "recording-1",
        "title": "Bole Chudiyan",
        "artists": ["Kavita K. Subramaniam"],
        "length_ms": 300000,
        "disambiguation": "Album version",
    }

    results = filter_soundtrack_recordings([recording])

    assert results == [recording]


def test_handles_invalid_input():
    assert filter_soundtrack_recordings(None) == []
    assert filter_soundtrack_recordings([None, {}, "invalid"]) == []
