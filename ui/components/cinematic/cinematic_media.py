"""Music, soundtrack discoveries, reviews and ratings for FeelFlix."""

import streamlit as st


def _value(data, *keys):
    if not isinstance(data, dict):
        return None

    for key in keys:
        value = data.get(key)

        if value is None:
            continue

        if isinstance(value, str):
            value = value.strip()
            if not value or value.upper() == "N/A":
                continue

        return value

    return None


def _recording_list(enrichment):
    recordings = enrichment.get("musicbrainz") or []

    if not isinstance(recordings, (list, tuple)):
        return []

    return [
        recording
        for recording in recordings
        if isinstance(recording, dict)
    ]


def display_music_section(movie, enrichment=None):
    """Display available songs and soundtrack discoveries."""

    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    st.subheader("Music & Songs")

    songs = _value(movie, "songs", "soundtrack", "music")
    recordings = _recording_list(enrichment)

    if isinstance(songs, str):
        songs = [songs]
    elif not isinstance(songs, (list, tuple)):
        songs = []

    if songs:
        st.markdown("**Available Movie Music**")

        for song in songs:
            if isinstance(song, dict):
                title = song.get("title") or song.get("name")
                artist = song.get("artist") or song.get("singer")
                if title:
                    st.write(
                        f"**{title}**"
                        + (f" — {artist}" if artist else "")
                    )
            elif song:
                st.write(f"• {song}")

    if recordings:
        st.divider()
        st.markdown("**MusicBrainz Recording Discoveries**")
        st.caption(
            "Search matches only. Their association with this film "
            "has not been independently verified."
        )

        for recording in recordings[:10]:
            title = recording.get("title") or "Untitled recording"
            artists = recording.get("artists") or []

            if isinstance(artists, str):
                artist_text = artists
            else:
                artist_text = ", ".join(
                    str(artist) for artist in artists if artist
                )

            st.markdown(
                f"**{title}**"
                + (f" — {artist_text}" if artist_text else "")
            )

    if not songs and not recordings:
        st.info("Soundtrack information is not available yet.")


def _rating_card(label, value, suffix=""):
    if value is None:
        return

    st.metric(label, f"{value}{suffix}")


def display_reviews_section(movie, enrichment=None):
    """Display only ratings and reviews supported by available data."""

    movie = movie if isinstance(movie, dict) else {}
    enrichment = enrichment if isinstance(enrichment, dict) else {}

    omdb = enrichment.get("omdb")
    omdb = omdb if isinstance(omdb, dict) else {}

    st.subheader("Reviews & Ratings")

    imdb_rating = _value(omdb, "imdb_rating")
    database_rating = _value(
        movie, "vote_average", "rating"
    )
    vote_count = _value(
        movie, "vote_count", "votes", "imdb_votes"
    )

    ratings = []

    if imdb_rating:
        ratings.append(("IMDb Rating", str(imdb_rating)))

    if database_rating is not None:
        ratings.append(("FeelFlix Database Rating", str(database_rating)))

    if ratings:
        columns = st.columns(len(ratings))

        for column, (label, value) in zip(columns, ratings):
            with column:
                _rating_card(label, value)

    if vote_count is not None:
        st.caption(f"Available votes: {vote_count}")

    reviews = _value(movie, "reviews", "user_reviews")

    if isinstance(reviews, str):
        reviews = [reviews]

    if isinstance(reviews, (list, tuple)) and reviews:
        st.divider()
        st.markdown("**Available Reviews**")

        for review in reviews[:10]:
            if isinstance(review, dict):
                author = review.get("author") or "Reviewer"
                content = (
                    review.get("content")
                    or review.get("review")
                )
                review_rating = review.get("rating")

                if content:
                    with st.container(border=True):
                        st.markdown(f"**{author}**")
                        if review_rating is not None:
                            st.caption(f"Rating: {review_rating}")
                        st.write(content)
            elif review:
                st.write(str(review))

    else:
        st.info("Written reviews are not available yet.")

    if not ratings and vote_count is None and not reviews:
        st.caption("No additional rating or review information found.")


def display_movie_media(movie, enrichment=None):
    """Display music and reviews in separate tabs."""

    music_tab, reviews_tab = st.tabs([
        "Music & Songs",
        "Reviews & Ratings",
    ])

    with music_tab:
        display_music_section(movie, enrichment)

    with reviews_tab:
        display_reviews_section(movie, enrichment)
