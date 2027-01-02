
"""
FeelFlix - API Client

Local mode:
Streamlit localhost -> FastAPI localhost

Cloud mode:
Streamlit Cloud -> Cloudflare Tunnel -> Local FastAPI
"""

import logging
import os

import requests
import streamlit as st


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

STREAMLIT_APP_URL = (
    "https://movierecommendationbot-2-ecow7hz5bj5v9xcfd97zyh.streamlit.app"
)

LOCAL_API_BASE_URL = "http://127.0.0.1:8000"

CLOUDFLARE_API_BASE_URL = (
    "https://growth-structures-dance-furnishings.trycloudflare.com"
)


def get_api_base_url():
    """
    Cloud mode uses Streamlit Cloud Secrets.
    Local mode uses localhost.
    """

    try:
        secrets_url = str(
            st.secrets.get("FEELFLIX_API_BASE_URL", "")
        ).strip()
    except Exception:
        secrets_url = ""

    environment_url = os.getenv(
        "FEELFLIX_API_BASE_URL", ""
    ).strip()

    # Cloud Secrets have priority.
    if secrets_url:
        api_url = secrets_url

    # Environment variable is the secondary override.
    elif environment_url:
        api_url = environment_url

    # Local development default.
    else:
        api_url = LOCAL_API_BASE_URL

    api_url = api_url.rstrip("/")

    logger.info("FeelFlix backend URL selected: %s", api_url)

    return api_url


API_BASE_URL = get_api_base_url()

CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
CHAT_STREAM_ENDPOINT = f"{API_BASE_URL}/chat/stream"
RECOMMEND_ENDPOINT = f"{API_BASE_URL}/recommend"
RESET_ENDPOINT = f"{API_BASE_URL}/reset-chat"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

REQUEST_TIMEOUT = 120

logger.info("FeelFlix frontend: %s", STREAMLIT_APP_URL)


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
            logger.error("Unexpected API response format.")

            return {
                "success": False,
                "message": "The server returned an unexpected response format."
            }

        return result

    except requests.exceptions.Timeout:
        logger.exception("FeelFlix API request timed out.")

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
            message = (
                error_data.get("detail", "The server returned an error.")
                if isinstance(error_data, dict)
                else "The server returned an error."
            )
        except ValueError:
            message = "The server returned an error."

        return {
            "success": False,
            "message": str(message)
        }

    except requests.exceptions.RequestException:
        logger.exception("Unexpected network error.")

        return {
            "success": False,
            "message": "An unexpected network error occurred."
        }

    except ValueError:
        logger.exception("Invalid backend JSON response.")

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
    payload = {
        "message": message,
        "conversation_context": conversation_context or {},
        "limit": limit,
        "selected_filters": selected_filters or {},
    }

    if conversation_id:
        payload["conversation_id"] = str(conversation_id)

    return make_api_request(
        method="POST",
        endpoint=CHAT_ENDPOINT,
        payload=payload,
    )



def send_chat_message_stream(
    message,
    conversation_context=None,
    limit=10,
    selected_filters=None,
    conversation_id=None,
    on_chunk=None,
):
    """Send a chat request and receive progressive SSE responses."""

    payload = {
        "message": message,
        "conversation_context": conversation_context or {},
        "limit": limit,
        "selected_filters": selected_filters or {},
    }

    if conversation_id:
        payload["conversation_id"] = str(conversation_id)

    current_event = None
    result = None

    try:
        with requests.post(
            CHAT_STREAM_ENDPOINT,
            json=payload,
            stream=True,
            timeout=(10, REQUEST_TIMEOUT),
            headers={"Accept": "text/event-stream"},
        ) as response:

            response.raise_for_status()
            response.encoding = "utf-8"

            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue

                if line.startswith("event:"):
                    current_event = line[6:].strip()

                elif line.startswith("data:"):
                    data = line[5:].strip()

                    try:
                        event_data = __import__("json").loads(data)
                    except ValueError:
                        logger.warning("Invalid SSE event data received.")
                        continue

                    if current_event == "chunk":
                        chunk = event_data.get("text", "")

                        if chunk and callable(on_chunk):
                            on_chunk(chunk)

                    elif current_event == "complete":
                        result = event_data

                    elif current_event == "error":
                        return {
                            "success": False,
                            "message": event_data.get(
                                "message",
                                "Something went wrong. Please try again.",
                            ),
                        }

                    current_event = None

        if isinstance(result, dict):
            return result

        return {
            "success": False,
            "message": "The streaming connection ended before completion.",
        }

    except requests.exceptions.Timeout:
        logger.exception("FeelFlix streaming request timed out.")
        return {
            "success": False,
            "message": "The server took too long to respond. Please try again.",
        }

    except requests.exceptions.ConnectionError:
        logger.exception("Unable to connect to FeelFlix streaming endpoint.")
        return {
            "success": False,
            "message": "Cannot connect to FeelFlix backend. Please check the connection.",
        }

    except requests.exceptions.HTTPError as error:
        logger.error("FeelFlix streaming HTTP error: %s", error)
        return {
            "success": False,
            "message": "The server returned an error.",
        }

    except requests.exceptions.RequestException:
        logger.exception("Unexpected streaming network error.")
        return {
            "success": False,
            "message": "An unexpected network error occurred.",
        }


# --------------------------------------------------
# RECOMMENDATION API
# --------------------------------------------------

def get_recommendations(
    query,
    limit=10,
    filters=None,
):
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

    return make_api_request(
        method="GET",
        endpoint=HEALTH_ENDPOINT,
        timeout=15,
    )
 
