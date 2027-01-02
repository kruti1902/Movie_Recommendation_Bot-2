"""Quality filtering for discovered movie soundtrack recordings."""

import re
import unicodedata


_GENERIC_TITLES = {
    "soundtrack",
    "original soundtrack",
    "original motion picture soundtrack",
    "ost",
}


def _normalise(value):
    value = unicodedata.normalize("NFKC", str(value or ""))
    value = value.casefold()
    value = re.sub(r"[\W_]+", " ", value)
    return " ".join(value.split())


def filter_soundtrack_recordings(recordings):
    """Remove generic entries and duplicate title/artist combinations."""

    if not isinstance(recordings, list):
        return []

    output = []
    seen = set()

    for recording in recordings:
        if not isinstance(recording, dict):
            continue

        title = recording.get("title")
        if not isinstance(title, str) or not title.strip():
            continue

        normalized_title = _normalise(title)

        if normalized_title in _GENERIC_TITLES:
            continue

        artists = recording.get("artists")
        if not isinstance(artists, list):
            artists = []

        normalized_artists = tuple(
            sorted(
                _normalise(artist)
                for artist in artists
                if isinstance(artist, str) and artist.strip()
            )
        )

        identity = (normalized_title, normalized_artists)

        if identity in seen:
            continue

        seen.add(identity)
        output.append(dict(recording))

    return output
