"""
FeelFlix - Redis Conversation Session Store
"""

import json
import logging

import redis
from redis.exceptions import RedisError

from app.config import settings


logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
SESSION_KEY_PREFIX = "feelflix:conversation:"

redis_client = redis.Redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
)


def _session_key(conversation_id):
    if not conversation_id:
        raise ValueError("conversation_id is required")

    return f"{SESSION_KEY_PREFIX}{conversation_id}"


def get_session(conversation_id):
    """Retrieve conversation context from Redis."""

    try:
        data = redis_client.get(_session_key(conversation_id))

        if not data:
            return None

        context = json.loads(data)

        return context if isinstance(context, dict) else None

    except (RedisError, ValueError, TypeError):
        logger.exception("Unable to retrieve Redis conversation.")
        return None


def save_session(conversation_id, context):
    """Save conversation context with a seven-day expiry."""

    try:
        if not isinstance(context, dict):
            return False

        redis_client.setex(
            _session_key(conversation_id),
            SESSION_TTL_SECONDS,
            json.dumps(context),
        )

        return True

    except (RedisError, ValueError, TypeError):
        logger.exception("Unable to save Redis conversation.")
        return False


def delete_session(conversation_id):
    """Delete one conversation from Redis."""

    try:
        redis_client.delete(_session_key(conversation_id))
        return True

    except (RedisError, ValueError, TypeError):
        logger.exception("Unable to delete Redis conversation.")
        return False
