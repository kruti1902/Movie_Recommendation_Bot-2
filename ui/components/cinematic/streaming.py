"""Verified streaming availability for cinematic movie pages."""

import html
import streamlit as st


def _safe(value):
    return html.escape(str(value or ""), quote=True)


def _provider_groups(provider_data):
    if not isinstance(provider_data, dict):
        return {}

    return provider_data.get("providers") or {}


def display_streaming_section(provider_data):
    """Display region-specific streaming providers without fake links."""

    st.subheader("Where to Watch")

    if not isinstance(provider_data, dict):
        st.info(
            "Streaming availability has not been verified "
            "for this movie."
        )
        return

    region = provider_data.get("region", "IN")
    groups = _provider_groups(provider_data)

    labels = {
        "flatrate": "Subscription",
        "rent": "Rent",
        "buy": "Buy",
        "free": "Free",
        "ads": "Free with Ads",
    }

    found = False

    for category, label in labels.items():
        providers = groups.get(category) or []

        if not providers:
            continue

        found = True
        st.markdown(f"**{label}**")

        columns = st.columns(min(len(providers), 3))

        for index, provider in enumerate(providers):
            with columns[index % len(columns)]:
                name = provider.get("provider_name", "Unknown provider")
                logo_path = provider.get("logo_path")

                st.container(border=True)

                with st.container(border=True):
                    if logo_path:
                        logo_url = (
                            "https://image.tmdb.org/t/p/w92/"
                            + str(logo_path).lstrip("/")
                        )
                        st.image(logo_url, width=52)

                    st.write(name)

                    st.caption(
                        "Availability reported for "
                        + str(region)
                    )

    if not found:
        st.info(
            "No streaming providers were returned for "
            f"region {region}. This does not confirm that "
            "the movie is unavailable everywhere."
        )

    provider_link = provider_data.get("link")

    if provider_link:
        st.link_button(
            "View provider availability",
            provider_link,
            use_container_width=True,
        )

    st.caption(
        "Provider information is sourced from TMDB. "
        "Availability may change. Provider listings do not "
        "guarantee a direct movie-page link."
    )
