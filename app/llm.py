
"""
FeelFlix - Gemini AI Integration

Connects the application to Gemini.
Provides AI response generation with timeout protection,
controlled retries, structured JSON output and error handling.
"""

import json
import logging
import time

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

GEMINI_TIMEOUT_MS = 10000

# SDK-level retries
GEMINI_RETRY_ATTEMPTS = 1

# Application-level retries
GEMINI_MAX_ATTEMPTS = 1
GEMINI_RETRY_DELAY = 0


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

    try:
        status_code = int(status_code)
    except (TypeError, ValueError):
        status_code = None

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
        or "503" in error_message
        or "502" in error_message
        or "500" in error_message
    ):
        return "server_error"

    return "general_error"


# =====================================================
# 6. GEMINI REQUEST WITH CONTROLLED RETRIES
# =====================================================

def generate_content_with_retry(**kwargs):
    """
    Execute a Gemini request with controlled retries.

    Retries temporary server errors and timeouts.
    Does not retry quota or general errors.
    """

    for attempt in range(1, GEMINI_MAX_ATTEMPTS + 1):

        try:

            return client.models.generate_content(
                **kwargs
            )

        except Exception as error:

            error_type = classify_gemini_error(error)

            retryable_errors = (
                "server_error",
                "timeout"
            )

            if error_type not in retryable_errors:
                raise

            if attempt >= GEMINI_MAX_ATTEMPTS:
                logger.error(
                    "Gemini failed after %s attempts.",
                    GEMINI_MAX_ATTEMPTS
                )
                raise

            delay = GEMINI_RETRY_DELAY * attempt

            logger.warning(
                "Gemini temporary error: %s. "
                "Attempt %s/%s failed. "
                "Retrying in %s seconds.",
                error_type,
                attempt,
                GEMINI_MAX_ATTEMPTS,
                delay
            )

            time.sleep(delay)


# =====================================================
# 7. GENERATE AI RESPONSE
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

        response = generate_content_with_retry(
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
# =====================================================
# 8. STREAM AI RESPONSE
# =====================================================

def stream_response(prompt: str):
    """Stream actual Gemini-generated text chunks."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    try:
        logger.info("Starting Gemini streaming request...")

        stream = client.models.generate_content_stream(
            model=settings.GEMINI_MODEL,
            contents=prompt,
        )

        received_text = False

        for chunk in stream:
            chunk_text = getattr(chunk, "text", None)

            if isinstance(chunk_text, str) and chunk_text:
                received_text = True
                yield chunk_text

        if not received_text:
            raise RuntimeError(
                "Gemini returned an empty streaming response."
            )

        logger.info("Gemini streaming completed.")

    except Exception as error:
        logger.exception("Gemini streaming failed.")

        error_type = classify_gemini_error(error)

        if error_type == "quota":
            raise RuntimeError(
                "GEMINI_QUOTA_EXHAUSTED: Gemini API quota reached."
            ) from error

        if error_type == "timeout":
            raise RuntimeError(
                "GEMINI_TIMEOUT: Gemini request timed out."
            ) from error

        if error_type == "server_error":
            raise RuntimeError(
                "GEMINI_SERVER_ERROR: Gemini is temporarily unavailable."
            ) from error

        raise RuntimeError(
            f"Gemini streaming failed: {error}"
        ) from error


# 8. GENERATE STRUCTURED JSON RESPONSE
# =====================================================

def generate_json_response(
    prompt: str,
    response_schema
) -> dict:
    """
    Generate a structured JSON response using Gemini.

    This helper is intended for:
        - Intent extraction
        - Emotion extraction
        - Movie preference extraction
        - Structured query understanding

    Args:
        prompt:
            Instructions sent to Gemini.

        response_schema:
            JSON schema or supported Pydantic schema
            defining the expected response structure.

    Returns:
        Parsed Python dictionary or list.

    Raises:
        ValueError:
            If prompt or response schema is invalid.

        RuntimeError:
            If Gemini request fails or returns invalid JSON.

    Important:
        This function only extracts structured information.
        Backend services must validate and execute movie searches.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if response_schema is None:
        raise ValueError(
            "A response schema is required for structured output."
        )

    try:

        logger.info(
            "Sending structured JSON request to Gemini..."
        )

        response = generate_content_with_retry(
            model=settings.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
            )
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
                "Gemini returned an empty structured response."
            )

            raise RuntimeError(
                "Gemini returned an empty structured response."
            )

        # ---------------------------------------------
        # PARSE JSON RESPONSE
        # ---------------------------------------------

        try:

            parsed_response = json.loads(
                response_text
            )

        except json.JSONDecodeError as error:

            logger.error(
                "Gemini returned invalid JSON: %s",
                error
            )

            raise RuntimeError(
                "Gemini returned an invalid JSON response."
            ) from error

        # ---------------------------------------------
        # VALIDATE RESPONSE TYPE
        # ---------------------------------------------

        if not isinstance(
            parsed_response,
            (dict, list)
        ):

            raise RuntimeError(
                "Gemini JSON response must be an object or list."
            )

        logger.info(
            "Gemini structured JSON response received successfully."
        )

        return parsed_response

    except Exception as error:

        error_type = classify_gemini_error(error)
        error_message = str(error)

        # ---------------------------------------------
        # HANDLE QUOTA ERROR - HTTP 429
        # ---------------------------------------------

        if error_type == "quota":

            logger.error(
                "Gemini structured request quota exhausted (429)."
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
                "Gemini structured request timed out."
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
                "Gemini structured request server error."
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
            "Gemini structured request failed: %s",
            error_message
        )

        raise RuntimeError(
            f"Gemini structured request failed: {error_message}"
        ) from error


# =====================================================
# 9. TEST GEMINI CONNECTION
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
# 10. MAIN
# =====================================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    test_gemini_connection()
