
"""
FeelFlix - API Client

Connects the Streamlit frontend to the FastAPI backend.

Frontend:
https://movierecommendationbot-2-ecow7hz5bj5v9xcfd97zyh.streamlit.app/

Backend:
https://floors-load-sun-villas.trycloudflare.com
"""

import logging
import os

import requests
import streamlit as st


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

# Frontend URL (for reference only)
STREAMLIT_APP_URL = (
    "https://movierecommendationbot-2-ecow7hz5bj5v9xcfd97zyh.streamlit.app"
)

# Public FastAPI backend URL
DEFAULT_API_BASE_URL = (
    "https://floors-load-sun-villas.trycloudflare.com"
)


def get_api_base_url():
    """
    Get the FastAPI backend URL.

    Priority:
    1. Streamlit Cloud Secrets
    2. Environment variable
    3. Default Cloudflare backend URL
    """

    try:
        secrets_url = st.secrets.get(
            "FEELFLIX_API_BASE_URL",
            ""
        )
    except Exception:
        secrets_url = ""

    environment_url = os.getenv(
        "FEELFLIX_API_BASE_URL",
        ""
    )

    api_url = (
        secrets_url
        or environment_url
        or DEFAULT_API_BASE_URL
    )

    return api_url.strip().rstrip("/")


# Initialize backend URL
API_BASE_URL = get_api_base_url()


# API endpoints
CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
RECOMMEND_ENDPOINT = f"{API_BASE_URL}/recommend"
RESET_ENDPOINT = f"{API_BASE_URL}/reset-chat"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"


# Request timeout
REQUEST_TIMEOUT = 120


logger.info("FeelFlix frontend: %s", STREAMLIT_APP_URL)
logger.info("FeelFlix backend: %s", API_BASE_URL)


# --------------------------------------------------
# COMMON API REQUEST
# --------------------------------------------------

def make_api_request(
    method,
    endpoint,
    payload=None,
    timeout=REQUEST_TIMEOUT,
):
    """Send an HTTP request to the FastAPI backend."""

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
                "message": "The server returned an unexpected response format."
            }

        return result

    except requests.exceptions.Timeout:
        logger.error("FeelFlix API request timed out.")

        return {
            "success": False,
            "message": "The server took too long to respond. Please try again."
        }

    except requests.exceptions.ConnectionError:
        logger.exception("Unable to connect to FeelFlix backend.")

        return {
            "success": False,
            "message": (
                "Cannot connect to FeelFlix backend. "
                "Please check the backend server and connection."
            )
        }

    except requests.exceptions.HTTPError as error:
        logger.error("FeelFlix API HTTP error: %s", error)

        try:
            error_data = response.json()
            message = error_data.get(
                "detail",
                "The server returned an error."
            ) if isinstance(error_data, dict) else "The server returned an error."

        except ValueError:
            message = "The server returned an error."

        return {
            "success": False,
            "message": str(message)
        }

    except requests.exceptions.RequestException:
        logger.exception("Unexpected FeelFlix API request error.")

        return {
            "success": False,
            "message": "An unexpected network error occurred."
        }

    except ValueError:
        logger.exception("Unable to decode FeelFlix API response.")

        return {
            "success": False,
            "message": "The backend returned an invalid response."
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

def reset_conversation(conversation_id=None):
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
