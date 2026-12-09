
"""
FeelFlix - UI Utilities

Contains helper functions used by the Streamlit frontend.
"""


"""
FeelFlix - User Interface Package
"""


from ui.utils.api_client import (
    send_chat_message,
    get_movie_recommendations,
    reset_conversation,
    check_backend_health,
)

__all__ = [
    "send_chat_message",
    "get_movie_recommendations",
    "reset_conversation",
    "check_backend_health",
]
