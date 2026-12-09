
"""
FeelFlix - Chat Interface

Displays user and assistant messages in the Streamlit application.
"""

import streamlit as st


def display_chat_message(role, content):
    """
    Display one chat message.

    Parameters:
        role: "user" or "assistant"
        content: Message text
    """

    if not content:
        return

    content = str(content)

    if role == "user":

        with st.chat_message("user"):
            st.markdown(content)

    else:

        with st.chat_message("assistant", avatar="🎬"):
            st.markdown(content)


def display_typing_message():
    """
    Display a loading indicator while FeelFlix processes a request.
    """

    with st.chat_message("assistant", avatar="🎬"):
        st.markdown("**FeelFlix is thinking...**")
        st.spinner("Understanding your mood and finding movies...")


def display_error_message(message):
    """
    Display an error message in the chat interface.
    """

    with st.chat_message("assistant", avatar="🎬"):
        st.error(message)


def display_welcome_message():
    """
    Display the initial welcome message.
    """

    st.markdown(
        """
        ### 🎬 Welcome to FeelFlix!

        Tell me how you are feeling or what kind of movie
        experience you want.

        I can help you discover movies based on:

        - Your current mood
        - The emotions you want to experience
        - Romance, comedy, thriller, and other genres
        - Storyline and ending preferences
        - Language and movie preferences

        **Example:**  
        "I've had a bad day. Suggest something funny and comforting."
        """
    )
