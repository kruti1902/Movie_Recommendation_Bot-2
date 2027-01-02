
"""
FeelFlix - Main FastAPI Application

Provides API endpoints for:
- General movie-related conversations
- Emotion-aware movie recommendations
- Movie search and details
- Movie comparisons
- Database statistics
- Conversation management
"""

import logging
import json
import queue
import threading
from uuid import UUID
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.db import test_database_connection
from app.ml.index_manager import initialize_hybrid_index

from app.chatbot.chat import (
    process_chat_message,
    reset_chat as reset_chat_context,
)

from app.chatbot.query_parser import parse_user_query
from app.chatbot.session_store import get_session, save_session, delete_session

from app.services.recommendation_service import (
    get_recommendations,
)

from app.services.response_service import (
    generate_recommendation_response,
)


# ============================================================
# 1. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="FeelFlix API",
    description=(
        "FeelFlix is an intelligent movie assistant supporting "
        "emotion-aware recommendations, movie search, movie "
        "details, comparisons and database-grounded queries."
    ),
    version="1.0.0",
)


# ============================================================
# 3. REQUEST MODELS
# ============================================================



@app.on_event("startup")
def startup_initialize_hybrid_index():
    """Initialize reusable TF-IDF and KNN indexes."""

    try:
        initialize_hybrid_index()
        logger.info("FeelFlix hybrid indexes are ready.")
    except Exception:
        logger.exception(
            "Hybrid index initialization failed. "
            "The API will continue with retrieval fallback."
        )


class ChatRequest(BaseModel):
    """Incoming chatbot request."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )

    conversation_context: Optional[Dict[str, Any]] = None
    conversation_id: Optional[UUID] = None

    # Optional filters selected in the Streamlit sidebar.
    selected_filters: Optional[Dict[str, Any]] = None

    limit: int = Field(
        default=10,
        ge=1,
        le=100,
    )


class ResetChatRequest(BaseModel):
    """Incoming conversation reset request."""

    conversation_id: Optional[UUID] = None


class RecommendationRequest(BaseModel):
    """Direct movie recommendation request."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )

    limit: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    # Filters selected by the user in Streamlit.
    filters: Optional[Dict[str, Any]] = None


# ============================================================
# 4. RESPONSE HELPERS
# ============================================================

def serialize_recommendations(recommendations):
    """Prepare movie records for JSON responses."""

    serialized = []

    for movie in recommendations:

        if not isinstance(movie, dict):
            continue

        serialized.append({
            key: value
            for key, value in movie.items()
        })

    return serialized


def get_emotion_analysis(parsed_query):
    """Extract emotion information from parsed query."""

    if not isinstance(parsed_query, dict):
        parsed_query = {}

    extraction = parsed_query.get(
        "raw_extraction",
        {},
    )

    if not isinstance(extraction, dict):
        extraction = {}

    return {
        "current_mood": (
            parsed_query.get("current_emotion")
            or parsed_query.get("current_mood")
            or extraction.get("current_emotion")
        ),

        "desired_experiences": (
            parsed_query.get("desired_experiences")
            or extraction.get("desired_experiences")
            or []
        ),

        "target_mood": (
            parsed_query.get("target_emotion")
            or parsed_query.get("target_mood")
            or extraction.get("target_emotion")
        ),

        "emotion_direction": (
            parsed_query.get("emotion_direction")
            or extraction.get("emotion_direction")
        ),
    }


# ============================================================
# 5. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():
    """Welcome endpoint."""

    return {
        "success": True,
        "application": "FeelFlix",
        "message": (
            "Welcome to FeelFlix - Your intelligent movie assistant!"
        ),
        "version": "1.0.0",
        "features": [
            "Emotion-aware movie recommendations",
            "Movie search",
            "Movie details",
            "Movie comparisons",
            "Metadata-based filtering",
            "Database statistics",
            "Natural language movie conversations",
        ],
    }


# ============================================================
# 6. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    """Check application and database health."""

    try:

        database_connected = test_database_connection()

        return {
            "success": database_connected,
            "application": "FeelFlix",

            "status": (
                "healthy"
                if database_connected
                else "unhealthy"
            ),

            "database": (
                "connected"
                if database_connected
                else "disconnected"
            ),
        }

    except Exception:

        logger.exception(
            "Health check failed."
        )

        return {
            "success": False,
            "application": "FeelFlix",
            "status": "unhealthy",
            "database": "disconnected",
        }


# ============================================================
# 7. MAIN CHAT ENDPOINT
# ============================================================

@app.post("/chat")
def chat(request: ChatRequest):
    """
    Main conversational endpoint.

    Flow:

        User message
            |
            v
        Main chatbot controller
            |
            v
        Query parsing and emotion understanding
            |
            v
        Conversation context
            |
            v
        Request routing
            |
            +----> Movie database queries
            |
            +----> Emotion-aware recommendations
            |
            +----> General conversation
            |
            v
        Response returned to frontend
    """

    try:

        user_message = request.message.strip()

        if not user_message:
            raise ValueError(
                "Message cannot be empty."
            )

        logger.info(
            "Received chatbot request."
        )

        # ----------------------------------------------------
        # RESTORE CONVERSATION CONTEXT FROM REDIS
        # ----------------------------------------------------

        conversation_id = (
            str(request.conversation_id)
            if request.conversation_id
            else None
        )

        stored_context = (
            get_session(conversation_id)
            if conversation_id
            else None
        )

        conversation_context = (
            stored_context
            if isinstance(stored_context, dict)
            else request.conversation_context or {}
        )

        # ----------------------------------------------------
        # PROCESS THROUGH CENTRAL CHATBOT CONTROLLER
        # ----------------------------------------------------

        result = process_chat_message(
            user_message=user_message,
            conversation_context=conversation_context,
            selected_filters=request.selected_filters or {},
            limit=request.limit,
        )

        if not isinstance(result, dict):
            raise RuntimeError(
                "Chatbot returned an invalid response."
            )

        # ----------------------------------------------------
        # EXTRACT RESPONSE DATA
        # ----------------------------------------------------

        parsed_query = result.get(
            "parsed_query",
            {},
        )

        if not isinstance(parsed_query, dict):
            parsed_query = {}

        response_text = result.get(
            "response",
            "I'm sorry, I couldn't process your request.",
        )

        recommendations = result.get(
            "recommendations",
            [],
        )

        if not isinstance(recommendations, list):
            recommendations = []

        recommendation_result = result.get(
            "recommendation_result"
        )

        database_result = result.get(
            "database_result"
        )

        movie_result = result.get(
            "movie_result"
        )

        conversation_context = result.get(
            "conversation_context",
            conversation_context,
        )

        # ----------------------------------------------------
        # SAVE UPDATED CONVERSATION CONTEXT TO REDIS
        # ----------------------------------------------------

        if conversation_id:
            save_session(
                conversation_id,
                conversation_context,
            )

        # ----------------------------------------------------
        # RETURN API RESPONSE
        # ----------------------------------------------------

        return {
            "success": result.get(
                "success",
                True,
            ),

            "message": response_text,
            "response": response_text,

            "parsed_query": parsed_query,

            "filters_applied": (
                recommendation_result.get(
                    "filters_applied",
                    {},
                )
                if isinstance(recommendation_result, dict)
                else {}
            ),

            "recommendations": serialize_recommendations(
                recommendations
            ),

            "total_recommendations": len(
                recommendations
            ),

            "recommendation_result": recommendation_result,

            "database_result": database_result,

            "movie_result": movie_result,

            "emotion_analysis": get_emotion_analysis(
                parsed_query
            ),

            "conversation_context": conversation_context,

            "conversation_id": conversation_id,

            "conversation_summary": result.get(
                "conversation_summary"
            ),
        }

    except ValueError as error:

        logger.warning(
            "Invalid chat request: %s",
            error,
        )

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:

        logger.exception(
            "Chat request failed."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Something went wrong while processing your request."
            ),
        )


# ============================================================
# 8. DIRECT RECOMMENDATION ENDPOINT
# ============================================================

@app.post("/recommend")
def recommend(request: RecommendationRequest):
    """
    Generate movie recommendations directly.

    Flow:

        User query
            |
            v
        Query parser
            |
            v
        Merge explicit Streamlit filters
            |
            v
        Movie retrieval
            |
            v
        Hard filtering
            |
            v
        Emotion-aware ranking
            |
            v
        Structured movie recommendations
    """

    try:

        logger.info(
            "Received direct recommendation request."
        )

        # ----------------------------------------------------
        # STEP 1: PARSE USER QUERY
        # ----------------------------------------------------

        parsed_query = parse_user_query(
            user_message=request.query,
        )

        if not isinstance(parsed_query, dict):
            parsed_query = {}

        # ----------------------------------------------------
        # STEP 2: APPLY EXPLICIT STREAMLIT FILTERS
        # ----------------------------------------------------

        selected_filters = request.filters or {}

        # Explicit user selections take priority over
        # automatically extracted query preferences.
        parsed_query.update(selected_filters)

        logger.info(
            "Direct recommendation filters: %s",
            list(selected_filters.keys()),
        )

        # ----------------------------------------------------
        # STEP 3: RUN EXISTING RECOMMENDATION PIPELINE
        # ----------------------------------------------------

        result = get_recommendations(
            user_query=request.query,
            parsed_query=parsed_query,
            limit=request.limit,
        )

        if not isinstance(result, dict):
            raise RuntimeError(
                "Recommendation service returned an invalid response."
            )

        recommendations = result.get(
            "recommendations",
            [],
        )

        if not isinstance(recommendations, list):
            recommendations = []

        # ----------------------------------------------------
        # STEP 4: RETURN STRUCTURED RESPONSE
        # ----------------------------------------------------

        return {
            "success": result.get(
                "success",
                True,
            ),

            "message": result.get(
                "message",
                "Movie recommendations generated successfully.",
            ),

            "recommendations": serialize_recommendations(
                recommendations
            ),

            "total_recommendations": len(
                recommendations
            ),

            "filters_applied": result.get(
                "filters_applied",
                {},
            ),

            "recommendation_result": result,
        }

    except ValueError as error:

        logger.warning(
            "Invalid recommendation request: %s",
            error,
        )

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:

        logger.exception(
            "Recommendation request failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate recommendations.",
        )


# ============================================================

# ============================================================
# 8A. STREAMING CHAT ENDPOINT
# ============================================================

@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """Stream general conversation while preserving normal routing."""

    conversation_id = (
        str(request.conversation_id)
        if request.conversation_id
        else None
    )

    stored_context = (
        get_session(conversation_id)
        if conversation_id
        else None
    )

    initial_context = (
        stored_context
        if isinstance(stored_context, dict)
        else request.conversation_context or {}
    )

    logger.info(
        "CHAT_HISTORY_LOAD conversation_id=%s source=%s shown_ids=%s shown_titles=%s",
        conversation_id,
        "redis" if isinstance(stored_context, dict) else "request",
        len(initial_context.get("shown_movie_ids", [])),
        len(initial_context.get("shown_movie_titles", [])),
    )

    event_queue = queue.Queue()
    finished = object()

    def process_request():
        try:
            def send_chunk(chunk):
                event_queue.put(("chunk", {"text": chunk}))

            result = process_chat_message(
                user_message=request.message.strip(),
                conversation_context=initial_context,
                selected_filters=request.selected_filters or {},
                limit=request.limit,
                on_stream_chunk=send_chunk,
            )

            if not isinstance(result, dict):
                raise RuntimeError("Invalid chatbot response.")

            context = result.get(
                "conversation_context",
                initial_context,
            )

            if conversation_id:
                save_session(conversation_id, context)

            parsed_query = result.get("parsed_query", {})
            if not isinstance(parsed_query, dict):
                parsed_query = {}

            recommendations = result.get("recommendations", [])
            if not isinstance(recommendations, list):
                recommendations = []

            recommendation_result = result.get(
                "recommendation_result"
            )

            response_text = result.get(
                "response",
                "I'm sorry, I couldn't process your request.",
            )

            payload = {
                "success": result.get("success", True),
                "message": response_text,
                "response": response_text,
                "parsed_query": parsed_query,
                "filters_applied": (
                    recommendation_result.get("filters_applied", {})
                    if isinstance(recommendation_result, dict)
                    else {}
                ),
                "recommendations": serialize_recommendations(
                    recommendations
                ),
                "total_recommendations": len(recommendations),
                "emotion_analysis": get_emotion_analysis(parsed_query),
                "conversation_context": context,
                "conversation_id": conversation_id,
                "conversation_summary": result.get(
                    "conversation_summary"
                ),
            }

            event_queue.put(("complete", payload))

        except Exception as error:
            logger.exception("Streaming chat request failed.")
            event_queue.put((
                "error",
                {"detail": str(error)},
            ))

        finally:
            event_queue.put(finished)

    def stream_events():
        worker = threading.Thread(
            target=process_request,
            daemon=True,
        )
        worker.start()

        while True:
            item = event_queue.get()

            if item is finished:
                break

            event_name, payload = item

            yield (
                f"event: {event_name}\n"
                f"data: {json.dumps(payload, default=str)}\n\n"
            )

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# 9. RESET CONVERSATION
# ============================================================

@app.post("/reset-chat")
def reset_chat(request: ResetChatRequest):
    """Reset one conversation and remove its Redis memory."""

    conversation_id = (
        str(request.conversation_id)
        if request.conversation_id
        else None
    )

    if conversation_id:
        delete_session(conversation_id)

    return {
        "success": True,
        "message": "Conversation reset successfully.",
        "conversation_context": reset_chat_context(),
        "conversation_id": conversation_id,
    }


# ============================================================
# 10. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
