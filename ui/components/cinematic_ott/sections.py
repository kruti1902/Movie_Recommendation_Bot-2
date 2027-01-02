"""Pure HTML builders. Every data value is escaped."""

from html import escape

from .adapter import as_dict, pick, safe_url


def e(value):
    return escape(str(value), quote=True)


def empty(text):
    return f'<p class="ff-empty">{e(text)}</p>'


def link(url, label, css):
    return (
        f'<a class="{css}" href="{e(url)}" '
        'target="_blank" rel="noopener noreferrer">'
        f'{label}</a>'
    )


def art(url, alt, css):
    style = ""
    if url:
        clean = url.replace("'", "%27").replace("(", "%28").replace(")", "%29")
        style = f' style="background-image:url(\'{e(clean)}\')"'

    return (
        f'<div class="{css}" role="img" aria-label="{e(alt)}"{style}>'
        f'<span>{e(alt[:1])}</span></div>'
    )


def cards(items, message):
    if not items:
        return empty(message)

    body = "".join(
        f'<figure class="ff-person">'
        f'{art(p["image"], p["name"], "ff-face")}'
        f'<figcaption><b>{e(p["name"])}</b>'
        f'{"<small>" + e(p["role"]) + "</small>" if p["role"] else ""}'
        f'</figcaption></figure>'
        for p in items
    )

    return f'<div class="ff-rail">{body}</div>'


def facts(rows):
    body = "".join(
        f"<div><dt>{e(key)}</dt><dd>{e(value)}</dd></div>"
        for key, value in rows if value
    )

    return f"<dl>{body}</dl>" if body else ""


def names(items):
    return ", ".join(person["name"] for person in items)


def overview(movie):
    synopsis = (
        f'<p>{e(movie["synopsis"])}</p>'
        if movie["synopsis"]
        else empty("No synopsis yet.")
    )

    return synopsis + facts([
        ("Release date", movie["released"]),
        ("Runtime", movie["runtime"]),
        ("Genres", ", ".join(movie["genres"])),
        ("Language", movie["language"]),
        ("Content rating", movie["certificate"]),
    ])


def story(movie):
    if movie["story"] and movie["story"] != movie["synopsis"]:
        return f'<p>{e(movie["story"])}</p>'

    return empty("No extended storyline is available for this title.")


def credits(movie):
    rows = [
        ("Director", names(movie["directors"])),
        ("Producers", names(movie["producers"])),
    ]

    rows += [
        (person["role"] or "Crew", person["name"])
        for person in movie["crew"]
    ]

    rows.append(("Cast", names(movie["cast"])))

    return facts(rows) or empty("No credits are available.")


def makers(movie):
    items = [
        {**person, "role": role}
        for key, role in (
            ("directors", "Director"),
            ("producers", "Producer"),
        )
        for person in movie[key]
    ]

    return cards(
        items,
        "No director or producer credits are available.",
    )


def songs(movie):
    output = []

    for raw in movie["songs"] if isinstance(movie["songs"], list) else []:
        data = {"title": raw} if isinstance(raw, str) else as_dict(raw)
        title = pick(data, "title", "name")

        if not title:
            continue

        url = safe_url(pick(data, "url", "listen_url"))
        subtitle = " / ".join(
            str(value)
            for value in (
                pick(data, "artist"),
                pick(data, "album", "release"),
            )
            if value
        )

        note = (
            ""
            if data.get("verified") is True
            else "<em>Not confirmed as official soundtrack</em>"
        )

        output.append(
            f'<article class="ff-song">'
            f'{art(safe_url(pick(data, "artwork_url", "cover_url", "image_url")), str(title), "ff-cover")}'
            f'<b>{e(title)}</b>'
            f'<small>{e(subtitle)}</small>'
            f'{note}'
            f'{link(url, "Listen", "ff-text") if url else ""}'
            f'</article>'
        )

    return (
        f'<div class="ff-rail">{"".join(output)}</div>'
        if output
        else empty("No soundtrack information is available.")
    )


def score(label, value):
    try:
        width = max(
            0,
            min(100, float(str(value).split("/")[0]) * 10),
        )
    except (TypeError, ValueError):
        width = 0

    return (
        f'<div class="ff-score"><small>{e(label)}</small>'
        f'<b>{e(value)}</b>'
        f'<i><i style="width:{width}%"></i></i></div>'
    )


def reviews(movie):
    output = "".join(
        score(label, movie[key])
        for label, key in (
            ("IMDb", "imdb"),
            ("FeelFlix", "rating"),
        )
        if movie[key]
    )

    if movie["votes"]:
        output += f'<p>{e(movie["votes"])} votes</p>'

    written = ""

    for raw in movie["reviews"] if isinstance(movie["reviews"], list) else []:
        data = {"content": raw} if isinstance(raw, str) else as_dict(raw)
        content = pick(data, "content", "text", "review")

        if content:
            written += (
                f'<blockquote>{e(content)}'
                f'<cite>{e(pick(data, "author", "source") or "")}</cite>'
                f'</blockquote>'
            )

    return (
        (output or empty("No ratings yet."))
        + (written or empty("No written reviews yet."))
    )


def watch(groups):
    if not groups:
        return empty("No streaming availability to show for this title.")

    output = ""

    for group, items in groups.items():
        tiles = "".join(
            f'<div class="ff-provider">'
            f'{art(provider["logo"], provider["name"], "ff-logo")}'
            f'<b>{e(provider["name"])}</b>'
            f'<small>{e(group)}</small>'
            f'{link(provider["url"], "Watch now", "ff-btn") if provider["url"] else "<small>No link provided</small>"}'
            f'</div>'
            for provider in items
        )

        output += f'<h3>{e(group)}</h3><div class="ff-rail">{tiles}</div>'

    return output


def watch_branded(providers):
    """Render movie-specific streaming providers with branded text tiles."""

    if not isinstance(providers, list) or not providers:
        return empty("No streaming availability to show for this title.")

    categories = {
        "sub": "Subscription",
        "subscription": "Subscription",
        "flatrate": "Subscription",
        "rent": "Rent",
        "buy": "Buy",
        "purchase": "Buy",
        "free": "Free",
        "ads": "Free with Ads",
    }

    brands = {
        "netflix": ("N", "netflix"),
        "prime video": ("prime", "prime"),
        "amazon": ("amazon", "amazon"),
        "hotstar": ("hotstar", "hotstar"),
        "jiohotstar": ("hotstar", "hotstar"),
        "appletv": ("tv+", "apple"),
        "apple tv": ("tv+", "apple"),
    }

    grouped = {}

    for raw in providers:
        data = as_dict(raw)
        name = pick(data, "name", "provider_name")
        kind = str(pick(data, "type", "availability_type") or "").lower()
        group = categories.get(kind)
        url = safe_url(pick(data, "web_url", "url", "link"))

        if not name or not group:
            continue

        key = (group, str(name).strip().lower(), url)
        item = grouped.setdefault(key, {
            "name": str(name).strip(),
            "url": url,
            "formats": set(),
            "prices": set(),
        })

        quality = pick(data, "format")
        price = pick(data, "price")

        if quality:
            item["formats"].add(str(quality).strip())

        if price is not None:
            item["prices"].add(str(price).strip())

    if not grouped:
        return empty("No streaming availability to show for this title.")

    sections = {}

    for (group, _, _), item in grouped.items():
        name = item["name"]
        brand, brand_class = brands.get(
            name.lower(),
            (name[:12], "generic"),
        )

        details = []

        if item["formats"]:
            details.append(" / ".join(sorted(item["formats"])))

        if item["prices"]:
            details.append(
                " / ".join(
                    f"₹{price}" for price in sorted(item["prices"])
                )
            )

        metadata = (
            f'<small class="ff-provider-detail">{e(" · ".join(details))}</small>'
            if details else ""
        )

        action = (
            link(item["url"], "Watch on " + e(name), "ff-btn")
            if item["url"]
            else '<small>No direct link available</small>'
        )

        tile = (
            f'<div class="ff-provider ff-provider-branded">'
            f'<div class="ff-brand-mark ff-brand-{brand_class}">'
            f'{e(brand)}</div>'
            f'<b>{e(name)}</b>'
            f'<small>{e(group)}</small>'
            f'{metadata}{action}</div>'
        )

        sections.setdefault(group, []).append(tile)

    return "".join(
        f'<h3>{e(group)}</h3>'
        f'<div class="ff-rail">{"".join(tiles)}</div>'
        for group, tiles in sections.items()
    )


def watch_icons(providers):
    """Render compact clickable OTT logos linked to movie-specific pages."""

    if not isinstance(providers, list) or not providers:
        return empty("No streaming availability to show for this title.")

    categories = {
        "sub": "Subscription",
        "subscription": "Subscription",
        "flatrate": "Subscription",
        "rent": "Rent",
        "buy": "Buy",
        "purchase": "Buy",
        "free": "Free",
        "ads": "Free with Ads",
    }

    provider_domains = {
        "netflix": "netflix.com",
        "prime video": "primevideo.com",
        "amazon": "amazon.com",
        "hotstar": "hotstar.com",
        "jiohotstar": "hotstar.com",
        "appletv": "tv.apple.com",
        "apple tv": "tv.apple.com",
    }

    grouped = {}

    for raw in providers:
        data = as_dict(raw)
        name = pick(data, "name", "provider_name")
        kind = str(pick(data, "type", "availability_type") or "").lower()
        category = categories.get(kind)
        movie_url = safe_url(pick(data, "web_url", "url", "link"))

        if not name or not category or not movie_url:
            continue

        clean_name = str(name).strip()
        key = (category, clean_name.lower(), movie_url)

        item = grouped.setdefault(key, {
            "name": clean_name,
            "url": movie_url,
            "logo": safe_url(pick(data, "logo_url", "logo_100px")),
            "formats": set(),
            "prices": set(),
        })

        quality = pick(data, "format")
        price = pick(data, "price")

        if quality:
            item["formats"].add(str(quality).strip())

        if price is not None:
            item["prices"].add(str(price).strip())

    if not grouped:
        return empty("No direct movie streaming links available.")

    sections = {}

    for (category, provider_key, _), item in grouped.items():
        domain = provider_domains.get(provider_key)

        logo_url = item["logo"]
        if not logo_url and domain:
            logo_url = (
                "https://www.google.com/s2/favicons"
                f"?domain={domain}&sz=128"
            )

        if not logo_url:
            continue

        details = []
        if item["formats"]:
            details.append(" / ".join(sorted(item["formats"])))
        if item["prices"]:
            details.append(
                " / ".join(f"₹{price}" for price in sorted(item["prices"]))
            )

        tooltip = item["name"] + " · " + category
        if details:
            tooltip += " · " + " · ".join(details)

        icon = (
            f'<a class="ff-provider-icon" href="{e(item["url"])}" '
            f'target="_blank" rel="noopener noreferrer" '
            f'title="{e(tooltip)}" aria-label="{e(tooltip)}">'
            f'<img src="{e(logo_url)}" alt="{e(item["name"])}" '
            f'loading="lazy"></a>'
        )

        sections.setdefault(category, []).append(icon)

    return "".join(
        f'<div class="ff-provider-icon-group">'
        f'<h3>{e(category)}</h3>'
        f'<div class="ff-provider-icon-row">{"".join(icons)}</div>'
        f'</div>'
        for category, icons in sections.items()
    )


def watch_premium_strips(providers):
    """Render category-wise premium OTT strips with visible provider details."""

    if not isinstance(providers, list) or not providers:
        return empty("No streaming availability to show for this title.")

    categories = {
        "sub": "Subscription",
        "subscription": "Subscription",
        "flatrate": "Subscription",
        "rent": "Rent",
        "buy": "Buy",
        "purchase": "Buy",
        "free": "Free",
        "ads": "Free with Ads",
    }

    provider_domains = {
        "netflix": "netflix.com",
        "prime video": "primevideo.com",
        "amazon": "amazon.com",
        "hotstar": "hotstar.com",
        "jiohotstar": "hotstar.com",
        "appletv": "tv.apple.com",
        "apple tv": "tv.apple.com",
    }

    sections = {}

    for raw in providers:
        data = as_dict(raw)
        name = pick(data, "name", "provider_name")
        kind = str(pick(data, "type", "availability_type") or "").lower()
        category = categories.get(kind)
        movie_url = safe_url(pick(data, "web_url", "url", "link"))

        if not name or not category or not movie_url:
            continue

        clean_name = str(name).strip()
        provider_key = clean_name.lower()
        key = (provider_key, movie_url)

        item = sections.setdefault(category, {}).setdefault(key, {
            "name": clean_name,
            "url": movie_url,
            "logo": safe_url(pick(data, "logo_url", "logo_100px")),
            "formats": set(),
            "prices": set(),
        })

        quality = pick(data, "format")
        price = pick(data, "price")

        if quality:
            item["formats"].add(str(quality).strip())

        if price is not None and str(price).strip():
            item["prices"].add(str(price).strip())

    if not sections:
        return empty("No direct movie streaming links available.")

    output = []

    for category, items in sections.items():
        providers_html = []

        for item in items.values():
            domain = provider_domains.get(item["name"].lower())
            logo_url = item["logo"]

            if not logo_url and domain:
                logo_url = (
                    "https://www.google.com/s2/favicons"
                    f"?domain={domain}&sz=128"
                )

            if not logo_url:
                continue

            details = []

            if item["formats"]:
                details.append(" / ".join(sorted(item["formats"])))

            for price in sorted(item["prices"]):
                price_text = price.strip()
                if not price_text.startswith(("₹", "Rs", "INR")):
                    price_text = f"₹{price_text}"
                details.append(price_text)

            detail_html = (
                f'<span class="ff-provider-info">'
                f'{e(" · ".join(details))}</span>'
                if details else ""
            )

            providers_html.append(
                f'<a class="ff-provider-icon" href="{e(item["url"])}" '
                f'target="_blank" rel="noopener noreferrer" '
                f'title="{e(item["name"] + " · " + category)}">'
                f'<img src="{e(logo_url)}" alt="" loading="lazy">'
                f'<span class="ff-provider-copy">'
                f'<strong>{e(item["name"])}</strong>'
                f'{detail_html}</span></a>'
            )

        if providers_html:
            output.append(
                f'<div class="ff-provider-premium-strip">'
                f'<h3>{e(category)}</h3>'
                f'<div class="ff-provider-icon-row">'
                f'{"".join(providers_html)}</div></div>'
            )

    return "".join(output) if output else empty(
        "No direct movie streaming links available."
    )
