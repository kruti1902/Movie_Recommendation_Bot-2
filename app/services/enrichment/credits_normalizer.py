"""Normalise optional movie credits into the FeelFlix OTT contract."""

def normalise_credits(data):
    """Convert StreamX credits into cast/director/producer/crew fields."""

    result = {
        "cast": [],
        "directors": [],
        "producers": [],
        "crew": [],
        "credits_source": None,
    }

    if not isinstance(data, dict) or data.get("ok") is not True:
        return result

    result["credits_source"] = data.get("source") or "StreamX"

    def normalise_person(person, role=None):
        if not isinstance(person, dict):
            return None

        name = person.get("name")
        if not isinstance(name, str) or not name.strip():
            return None

        image = person.get("image")
        if not isinstance(image, str) or not image.startswith(
            ("https://", "http://")
        ):
            image = None

        return {
            "name": name.strip(),
            "role": role,
            "image_url": image,
            "person_id": person.get("id"),
            "wikidata_id": person.get("wikidataId"),
        }

    def add_unique(category, person):
        if not person:
            return

        identity = person["name"].casefold()

        if not any(
            existing["name"].casefold() == identity
            for existing in result[category]
        ):
            result[category].append(person)

    for person in data.get("cast", []):
        add_unique("cast", normalise_person(person))

    for person in data.get("directors", []):
        add_unique(
            "directors",
            normalise_person(person, "Director"),
        )

    for person in data.get("crew", []):
        if not isinstance(person, dict):
            continue

        role = str(person.get("role") or "").strip().lower()

        if role == "director":
            add_unique(
                "directors",
                normalise_person(person, "Director"),
            )
        elif role in ("producer", "executive producer"):
            add_unique(
                "producers",
                normalise_person(person, role.title()),
            )
        else:
            add_unique(
                "crew",
                normalise_person(person, role.title() or "Crew"),
            )

    return result


def add_omdb_fallback(credits, omdb):
    """Fill missing director/cast names from OMDb without replacing StreamX data."""

    if not isinstance(credits, dict):
        credits = normalise_credits(None)

    if not isinstance(omdb, dict):
        return credits

    def add_names(category, raw_names, role=None):
        if not isinstance(raw_names, str) or not raw_names.strip():
            return

        existing = {
            person["name"].casefold()
            for person in credits.get(category, [])
            if isinstance(person, dict) and person.get("name")
        }

        for name in raw_names.split(","):
            name = name.strip()

            if not name or name.casefold() in existing:
                continue

            credits.setdefault(category, []).append({
                "name": name,
                "role": role,
                "image_url": None,
                "person_id": None,
                "wikidata_id": None,
                "metadata_source": "OMDb",
            })
            existing.add(name.casefold())

    if not credits.get("directors"):
        add_names("directors", omdb.get("director"), "Director")

    if not credits.get("cast"):
        add_names("cast", omdb.get("actors"))

    return credits
