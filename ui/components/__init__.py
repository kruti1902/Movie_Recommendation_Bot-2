
"""
FeelFlix - UI Components

Contains reusable Streamlit interface components.
"""

from ui.components.movie_cards import display_movie_cards
from ui.components.chat_interface import (
    display_chat_message,
    display_typing_message,
    display_error_message,
    display_welcome_message,
)

__all__ = [
    "display_movie_cards",
    "display_chat_message",
    "display_typing_message",
    "display_error_message",
    "display_welcome_message",
]
