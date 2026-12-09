"""
FeelFlix - Gemini AI Integration

Connects the application to Gemini.
Provides AI response generation with timeout protection,
controlled retries and error handling.
"""

import logging

from google import genai
from google.genai import types

from app.config import settings


# =====================================================
# 1. CONFIGURE LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# =====================================================
# 2. GEMINI CONFIGURATION
# =====================================================

GEMINI_TIMEOUT_MS = 20000

# Keep retries limited. Repeated retries can increase
# response time, especially when Gemini is unavailable.
GEMINI_RETRY_ATTEMPTS = 1


# =====================================================
# 3. CHECK GEMINI API KEY
# =====================================================

if not settings.GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. "
        "Please add your Gemini API key to the .env file."
    )


# =====================================================
# 4. CREATE GEMINI CLIENT
# =====================================================

client = genai.Client(
    api_key=settings.GEMINI_API_KEY,
    http_options=types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=GEMINI_RETRY_ATTEMPTS
        )
    )
)

logger.info(
    "Gemini client initialized. Timeout: %s seconds.",
    GEMINI_TIMEOUT_MS / 1000
)


# =====================================================
# 5. CLASSIFY GEMINI ERRORS
# =====================================================

def classify_gemini_error(error):
    """
    Identify common Gemini API errors.

    Returns:
        quota, timeout, server_error or general_error
    """

    error_message = str(error).lower()

    status_code = (
        getattr(error, "code", None)
        or getattr(error, "status_code", None)
    )

    if (
        status_code == 429
        or "resource_exhausted" in error_message
        or "quota" in error_message
        or "429" in error_message
    ):
        return "quota"

    if (
        status_code == 504
        or "deadline_exceeded" in error_message
        or "504" in error_message
        or "timeout" in error_message
        or "timed out" in error_message
    ):
        return "timeout"

    if (
        status_code in (500, 502, 503)
        or "servererror" in error_message
        or "internal server error" in error_message
    ):
        return "server_error"

    return "general_error"


# =====================================================
# 6. GENERATE AI RESPONSE
# =====================================================

def generate_response(prompt: str) -> str:
    """
    Send a prompt to Gemini and return its response.

    Args:
        prompt: Text instructions sent to Gemini.

    Returns:
        Gemini-generated text.

    Raises:
        ValueError: If the prompt is empty.
        RuntimeError: If Gemini request fails.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    try:

        logger.info("Sending request to Gemini...")

        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
        )

        response_text = getattr(
            response,
            "text",
            None
        )

        if (
            not isinstance(response_text, str)
            or not response_text.strip()
        ):
            logger.warning(
                "Gemini returned an empty response."
            )

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        logger.info(
            "Gemini response received successfully."
        )

        return response_text.strip()

    except Exception as error:

        error_type = classify_gemini_error(error)
        error_message = str(error)

        # ---------------------------------------------
        # HANDLE QUOTA ERROR - HTTP 429
        # ---------------------------------------------

        if error_type == "quota":

            logger.error(
                "Gemini quota exhausted (429). "
                "Check API quota and billing limits."
            )

            raise RuntimeError(
                "GEMINI_QUOTA_EXHAUSTED: "
                "Gemini API quota has been reached. "
                "Check your Google AI Studio quota or billing."
            ) from error

        # ---------------------------------------------
        # HANDLE TIMEOUT - HTTP 504
        # ---------------------------------------------

        if error_type == "timeout":

            logger.warning(
                "Gemini request timed out (504). "
                "The server did not complete the request in time."
            )

            raise RuntimeError(
                "GEMINI_TIMEOUT: "
                "Gemini did not respond within the allowed time. "
                "Please try again."
            ) from error

        # ---------------------------------------------
        # HANDLE SERVER ERRORS
        # ---------------------------------------------

        if error_type == "server_error":

            logger.error(
                "Gemini server error. "
                "The service may be temporarily unavailable."
            )

            raise RuntimeError(
                "GEMINI_SERVER_ERROR: "
                "Gemini is temporarily unavailable. "
                "Please try again later."
            ) from error

        # ---------------------------------------------
        # HANDLE OTHER ERRORS
        # ---------------------------------------------

        logger.error(
            "Gemini API request failed: %s",
            error_message
        )

        raise RuntimeError(
            f"Gemini API request failed: {error_message}"
        ) from error


# =====================================================
# 7. TEST GEMINI CONNECTION
# =====================================================

def test_gemini_connection() -> bool:
    """
    Check whether Gemini is responding successfully.

    Returns:
        True if Gemini responds successfully,
        otherwise False.
    """

    try:

        response = generate_response(
            "Reply with exactly: "
            "FeelFlix Gemini connection successful!"
        )

        print("\nGemini connected successfully!")
        print("Response:", response)

        return True

    except Exception as error:

        logger.error(
            "Gemini connection test failed: %s",
            error
        )

        print("\nGemini connection failed!")
        print("Error:", error)

        return False


# =====================================================
# 8. MAIN
# =====================================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    test_gemini_connection()
