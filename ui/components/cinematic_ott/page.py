"""Premium OTT-style movie detail page."""

import hashlib
import re
from urllib.parse import parse_qs, urlparse
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from . import sections as s
from .adapter import group_providers, normalise


CSS = Path(__file__).with_name("styles.css")

TABS = (
    ("Overview", s.overview),
    ("Story & Plot", s.story),
    ("Cast & Crew", s.credits),
    ("Actors & Actresses",
     lambda movie: s.cards(
         movie["cast"],
         "No cast information is available.",
     )),
    ("Director & Producers", s.makers),
    ("Music & Songs", s.songs),
    ("Reviews & Ratings", s.reviews),
)



def _youtube_embed_url(url):
    """Return a privacy-enhanced embed URL for a valid YouTube video."""
    if not isinstance(url, str):
        return None

    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower()
        video_id = None

        if host in ("youtu.be", "www.youtu.be"):
            video_id = parsed.path.strip("/").split("/")[0]
        elif host.endswith("youtube.com"):
            parts = parsed.path.strip("/").split("/")
            if parsed.path == "/watch":
                video_id = parse_qs(parsed.query).get("v", [None])[0]
            elif len(parts) >= 2 and parts[0] in ("embed", "shorts", "live"):
                video_id = parts[1]

        if video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            return f"https://www.youtube-nocookie.com/embed/{video_id}"

    except (TypeError, ValueError):
        return None

    return None


def build_html(movie, enrichment=None, providers=None):
    m = normalise(movie, enrichment)

    title = str(m["title"] or "Untitled")
    uid = "ff" + hashlib.md5(
        f"{title}{m['year']}".encode()
    ).hexdigest()[:8]

    e = s.e

    embed_url = _youtube_embed_url(m["trailer"])

    meta = "".join(
        f"<li>{e(value)}</li>"
        for value in (
            m["year"],
            m["certificate"],
            m["runtime"],
            m["language"],
        )
        if value
    )

    ratings = "".join(
        f'<div><small>{label}</small>'
        f'<b><span>★</span> {e(m[key])}</b></div>'
        for label, key in (
            ("IMDb rating", "imdb"),
            ("FeelFlix rating", "rating"),
        )
        if m[key]
    )

    chips = "".join(
        f"<li>{e(genre)}</li>"
        for genre in m["genres"]
    )

    credit = "".join(
        f"<p><b>{label}</b> {e(s.names(m[key][:3]))}</p>"
        for label, key in (
            ("Director", "directors"),
            ("Stars", "cast"),
        )
        if m[key]
    )

    tabs = "".join(
        f'<input type="radio" name="{uid}" '
        f'id="{uid}-{index}"'
        f'{" checked" if index == 0 else ""}>'
        f'<label for="{uid}-{index}">{e(label)}</label>'
        f'<section><h2>{e(label)}</h2>{function(m)}</section>'
        for index, (label, function) in enumerate(TABS)
    )

    glow = s.art(
        m["backdrop"] or m["poster"],
        title,
        "ff-glow",
    )

    return f"""
<div class="ff-ott">
{glow}

<header>
    <div>
        <h1>{e(title)}</h1>
        <ul class="ff-meta">{meta}</ul>
    </div>
    <div class="ff-ratings">{ratings}</div>
</header>

<div class="ff-stage">
    <div class="ff-poster-panel">
        <h3>Movie Poster</h3>
        {s.art(m["poster"], title, "ff-poster")}
    </div>
    <div class="ff-trailer-panel">
        <h3>Movie Trailer</h3>
        {(
            f'<iframe src="{s.e(embed_url)}" '
            'title="Movie trailer" '
            'allow="accelerometer; autoplay; clipboard-write; '
            'encrypted-media; gyroscope; picture-in-picture; web-share" '
            'referrerpolicy="strict-origin-when-cross-origin" '
            'allowfullscreen></iframe>'
        ) if embed_url else s.empty("No playable trailer is available.")}
    </div>
</div>

<ul class="ff-chips">{chips}</ul>

{f'<p class="ff-tagline">{e(m["tagline"])}</p>' if m["tagline"] else ""}

<p class="ff-lead">
    {e(m["synopsis"] or "No synopsis yet.")}
</p>

{credit}

<nav class="ff-actions">
    <a class="ff-btn ff-alt" href="#{uid}-watch">Where to watch</a>
    <a class="ff-btn ff-alt" href="#{uid}-info">More info</a>
</nav>

<div class="ff-tabs" id="{uid}-info">
    {tabs}
</div>

<div class="ff-watch" id="{uid}-watch">
    <h2>Where to watch</h2>
    {s.watch_premium_strips(providers)}
    <small>FeelFlix does not host or stream movies.</small>
</div>

</div>
"""


def render_ott_movie_page(movie, enrichment=None, providers=None):
    """Render the page from supplied data. Makes no API/database calls."""

    if not CSS.is_file():
        st.error("OTT stylesheet is missing.")
        return

    css = CSS.read_text(encoding="utf-8")
    html = build_html(movie, enrichment, providers)

    components.html(
        f"<style>{css}</style>{html}",
        height=1800,
        scrolling=True,
    )
