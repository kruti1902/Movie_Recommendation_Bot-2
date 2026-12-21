
"""
FeelFlix - API Client

Connects the Streamlit frontend to the FastAPI backend.

Supports:
1. Streamlit Cloud Secrets
2. Local environment variables
3. Local development fallback
"""

import logging
import os

import requests
import streamlit as st


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def get_api_base_url():
    """
    Get the backend URL in this priority order:

    1. Streamlit Cloud Secrets
    2. Environment variable
    3. Local development fallback
    """

    try:
        secrets_url = st.secrets.get(
            "FEELFLIX_API_BASE_URL",
            "",
        )
    except Exception:
        secrets_url = ""

    environment_url = os.getenv(
        "FEELFLIX_API_BASE_URL",
        "",
    )

    api_url = (
        secrets_url
        or environment_url
        or "http://127.0.0.1:8000"
    )

    return api_url.strip().rstrip("/")


API_BASE_URL = get_api_base_url()

CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
RECOMMEND_ENDPOINT = f"{API_BASE_URL}/recommend"
RESET_ENDPOINT = f"{API_BASE_URL}/reset-chat"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

REQUEST_TIMEOUT = 60


logger.info("FeelFlix API configured: %s", API_BASE_URL)


# --------------------------------------------------
# COMMON API REQUEST
# --------------------------------------------------

def make_api_request(
    method,
    endpoint,
    payload=None,
    timeout=REQUEST_TIMEOUT,
):
    """Send an HTTP request to the FeelFlix backend."""

    try:
        response = requests.request(
            method=method,
            url=endpoint,
            json=payload,
            timeout=timeout,
        )

        response.raise_for_status()

        result = response.json()

        if not isinstance(result, dict):

            logger.error(
                "FeelFlix API returned an unexpected response format."
            )

            return {
                "success": False,
                "message": (
                    "The server returned an unexpected response format."
                ),
            }

        return result

    except requests.exceptions.Timeout:

        logger.error("FeelFlix API request timed out.")

        return {
            "success": False,
            "message": (
                "The server took too long to respond. Please try again."
            ),
        }

    except requests.exceptions.ConnectionError:

        logger.exception(
            "Unable to connect to FeelFlix backend."
        )

        return {
            "success": False,
            "message": (
                "Cannot connect to FeelFlix backend. "
                "Please check the backend server and connection."
            ),
        }

    except requests.exceptions.HTTPError as error:

        logger.error(
            "FeelFlix API HTTP error: %s",
            error,
        )

        try:
            error_data = response.json()

            if isinstance(error_data, dict):
                message = error_data.get(
                    "detail",
                    "The server returned an error.",
                )
            else:
                message = "The server returned an error."

        except ValueError:
            message = "The server returned an error."

        return {
            "success": False,
            "message": str(message),
        }

    except requests.exceptions.RequestException:

        logger.exception(
            "Unexpected FeelFlix API request error."
        )

        return {
            "success": False,
            "message": (
                "An unexpected network error occurred."
            ),
        }

    except ValueError:

        logger.exception(
            "Unable to decode FeelFlix API response."
        )

        return {
            "success": False,
            "message": (
                "The backend returned an invalid response."
            ),
        }


# --------------------------------------------------
# CHAT API
# --------------------------------------------------


def send_chat_message(
    message,
    conversation_context=None,
    limit=10,
    selected_filters=None,
    conversation_id=None,
):
    """Send a chat message to the FastAPI backend."""

    payload = {
        "message": message,
        "conversation_context": conversation_context or {},
        "limit": limit,
        "selected_filters": selected_filters or {},
    }

    return make_api_request(
        method="POST",
        endpoint=CHAT_ENDPOINT,
        payload=payload,
    )



# --------------------------------------------------
# RECOMMENDATION API
# --------------------------------------------------

def get_recommendations(
    query,
    limit=10,
    filters=None,
):
    """Request movie recommendations from the backend."""

    payload = {
        "query": query,
        "limit": limit,
        "filters": filters or {},
    }

    return make_api_request(
        method="POST",
        endpoint=RECOMMEND_ENDPOINT,
        payload=payload,
    )


# --------------------------------------------------
# RESET CONVERSATION API
# --------------------------------------------------

def reset_conversation(
    conversation_id=None,
):
    """Reset the chatbot conversation."""

    payload = {}

    if conversation_id:
        payload["conversation_id"] = conversation_id

    return make_api_request(
        method="POST",
        endpoint=RESET_ENDPOINT,
        payload=payload,
    )


# --------------------------------------------------
# BACKEND HEALTH CHECK
# --------------------------------------------------

def check_backend_health():
    """Check whether the FastAPI backend is reachable."""

    return make_api_request(
        method="GET",
        endpoint=HEALTH_ENDPOINT,
        timeout=15,
    )
