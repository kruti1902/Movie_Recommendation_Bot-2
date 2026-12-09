"""
FeelFlix - API Client

Connects the Streamlit frontend to the FastAPI backend.
"""

import logging
import os
import requests


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

# Can be overridden when deploying:
# FEELFLIX_API_BASE_URL=https://your-backend-url
API_BASE_URL = os.getenv(
    "FEELFLIX_API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
RECOMMEND_ENDPOINT = f"{API_BASE_URL}/recommend"
RESET_ENDPOINT = f"{API_BASE_URL}/reset-chat"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

REQUEST_TIMEOUT = 60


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
            logger.error("FeelFlix API returned an unexpected response format.")
            return {
                "success": False,
                "message": "The server returned an unexpected response format.",
            }

        return result

    except requests.exceptions.Timeout:

        logger.error("FeelFlix API request timed out.")

        return {
            "success": False,
            "message": "The server took too long to respond. Please try again.",
        }

    except requests.exceptions.ConnectionError:

        logger.error("Unable to connect to FeelFlix backend.")

        return {
            "success": False,
            "message": (
                "Cannot connect to FeelFlix backend. "
                "Please make sure the FastAPI server is running."
            ),
        }

    except requests.exceptions.HTTPError as error:

        logger.error("FeelFlix API HTTP error: %s", error)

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
            message = "The server returned an invalid error response."

        return {
            "success": False,
            "message": str(message),
        }

    except requests.exceptions.RequestException as error:

        logger.error("FeelFlix API request failed: %s", error)

        return {
            "success": False,
            "message": "Unable to communicate with FeelFlix server.",
        }

    except ValueError:

        logger.error("FeelFlix API returned invalid JSON.")

        return {
            "success": False,
            "message": "The server returned an invalid response.",
        }


# --------------------------------------------------
# SEND CHAT MESSAGE
# --------------------------------------------------

def send_chat_message(
    message,
    conversation_context=None,
    limit=5,
    selected_filters=None,
):
    """Send a user message, context and optional sidebar filters."""

    if not isinstance(message, str) or not message.strip():

        return {
            "success": False,
            "message": "Please enter a message.",
        }

    payload = {
        "message": message.strip(),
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
# GET DIRECT RECOMMENDATIONS
# --------------------------------------------------

def get_movie_recommendations(
    query,
    limit=10,
):
    """Request movie recommendations directly."""

    if not isinstance(query, str) or not query.strip():

        return {
            "success": False,
            "message": "Please enter a movie request.",
        }

    payload = {
        "query": query.strip(),
        "limit": limit,
    }

    return make_api_request(
        method="POST",
        endpoint=RECOMMEND_ENDPOINT,
        payload=payload,
    )


# --------------------------------------------------
# RESET CONVERSATION
# --------------------------------------------------

def reset_conversation():
    """Reset the backend conversation endpoint."""

    return make_api_request(
        method="POST",
        endpoint=RESET_ENDPOINT,
    )


# --------------------------------------------------
# CHECK BACKEND HEALTH
# --------------------------------------------------

def check_backend_health():
    """Check whether the FeelFlix backend is running."""

    return make_api_request(
        method="GET",
        endpoint=HEALTH_ENDPOINT,
        timeout=10,
    )


# --------------------------------------------------
# MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    print("\n========== FEELFLIX API CLIENT TEST ==========")

    result = check_backend_health()

    if result.get("success"):

        print("Backend connection successful!")
        print("Application:", result.get("application"))
        print("Status:", result.get("status"))
        print("Database:", result.get("database"))

    else:

        print("Backend connection failed.")
        print(result.get("message"))