
"""
FeelFlix - Streamlit Frontend

Premium glassmorphism interface for the emotion-aware
movie recommendation chatbot.
"""

import sys
from uuid import uuid4
from pathlib import Path

# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

import streamlit as st

from ui.utils.api_client import (
    send_chat_message,
    reset_conversation,
)

from ui.components.movie_cards import display_movie_cards
from ui.components.cinematic.movie_page import display_cinematic_movie_page
from ui.components.chat_interface import display_chat_message


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FeelFlix | Your Personal Movie Companion",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_context" not in st.session_state:
    st.session_state.conversation_context = {}

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid4())

if "recommendations" not in st.session_state:
    st.session_state.recommendations = []

if "selected_movie_detail" not in st.session_state:
    st.session_state.selected_movie_detail = None

if "selected_language" not in st.session_state:
    st.session_state.selected_language = "Any"

if "selected_genres" not in st.session_state:
    st.session_state.selected_genres = []

if "min_rating" not in st.session_state:
    st.session_state.min_rating = 0.0

if "min_year" not in st.session_state:
    st.session_state.min_year = 1900

if "max_year" not in st.session_state:
    st.session_state.max_year = 2026


# --------------------------------------------------
# FILTER RESET FUNCTION
# --------------------------------------------------

def clear_movie_filters():
    st.session_state.selected_language = "Any"
    st.session_state.selected_genres = []
    st.session_state.min_rating = 0.0
    st.session_state.min_year = 1900
    st.session_state.max_year = 2026


# --------------------------------------------------
# CUSTOM CSS - FEELFLIX PREMIUM GLASS UI
# --------------------------------------------------

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --bg: #080e16;
        --surface: rgba(19, 31, 43, 0.78);
        --surface-light: rgba(29, 46, 60, 0.78);
        --text: #f4f8fb;
        --muted: #a9bac8;
        --cyan: #55e0d0;
        --blue: #67baff;
        --border: rgba(153, 210, 220, 0.16);
        --shadow: rgba(0, 0, 0, 0.28);
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 5% 5%,
                rgba(30, 125, 132, 0.18),
                transparent 35%
            ),
            radial-gradient(
                ellipse at 95% 10%,
                rgba(44, 112, 177, 0.16),
                transparent 34%
            ),
            linear-gradient(
                135deg,
                #080e16 0%,
                #0b1520 52%,
                #101c29 100%
            );

        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 14, 22, 0.65);
    }

    [data-testid="stMain"] .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 8rem;
    }

    /* SIDEBAR GLASS */

    [data-testid="stSidebar"] {
        background: rgba(12, 23, 34, 0.94);
        border-right: 1px solid var(--border);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }

    /* BRAND */

    .ff-brand {
        display: flex;
        align-items: center;
        gap: 13px;
        margin-bottom: 5px;
    }

    .ff-brand-icon {
        width: 48px;
        height: 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 15px;

        background: linear-gradient(
            135deg,
            #37cbbb,
            #429bd8
        );

        box-shadow: 0 8px 25px rgba(55, 203, 187, 0.22);
        font-size: 24px;
    }

    .ff-brand-name {
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -1px;
        color: #ffffff;
    }

    .ff-sidebar-tagline {
        font-size: 12px;
        color: #a8bdc9;
        margin: 8px 0 18px 2px;
    }

    .ff-sidebar-heading {
        font-size: 12px;
        color: #a9eee5;
        font-weight: 800;
        letter-spacing: 1.2px;
        margin: 17px 0 11px 0;
    }

    /* SIDEBAR GLASS CARD */

    .ff-how-card {
        background: linear-gradient(
            145deg,
            rgba(85, 224, 208, 0.075),
            rgba(255, 255, 255, 0.025)
        );
        border: 1px solid rgba(130, 210, 210, 0.17);
        border-radius: 16px;
        padding: 12px 14px;
        margin: 9px 0 17px 0;
        box-shadow: 0 8px 25px var(--shadow);
    }

    .ff-how-step {
        display: flex;
        gap: 12px;
        align-items: center;
        color: #dce9ed;
        font-size: 12px;
        line-height: 1.65;
        margin: 12px 0;
    }

    .ff-step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex: 0 0 25px;
        width: 25px;
        height: 25px;
        border-radius: 9px;
        background: rgba(85, 224, 208, 0.15);
        border: 1px solid rgba(85, 224, 208, 0.22);
        color: #82eee1;
        font-size: 11px;
        font-weight: 800;
    }

    /* SIDEBAR FILTER LABELS AND CONTROLS */

    [data-testid="stSidebar"] [data-testid="stSelectbox"],
    [data-testid="stSidebar"] [data-testid="stMultiSelect"],
    [data-testid="stSidebar"] [data-testid="stSlider"],
    [data-testid="stSidebar"] [data-testid="stNumberInput"] {
        margin-bottom: 12px;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        border-radius: 11px;
        border-color: rgba(130, 210, 210, 0.24);
        background: #172635;
        min-height: 42px;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] input {
        color: #f1f7fa !important;
    }

    /* HERO */

    .ff-hero {
        position: relative;
        overflow: hidden;

        padding: 39px 38px;
        margin: 5px 0 30px 0;

        border: 1px solid rgba(124, 209, 209, 0.22);
        border-radius: 25px;

        background:
            radial-gradient(
                circle at 90% 10%,
                rgba(85, 224, 208, 0.18),
                transparent 30%
            ),
            linear-gradient(
                115deg,
                rgba(25, 78, 87, 0.72),
                rgba(19, 51, 73, 0.80),
                rgba(23, 37, 56, 0.86)
            );

        box-shadow:
            0 20px 55px rgba(0, 0, 0, 0.25),
            inset 0 1px 0 rgba(255,255,255,0.08);

        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);

        animation: fadeIn 0.8s ease;
    }

    .ff-hero::after {
        content: "🎬";
        position: absolute;
        right: 45px;
        top: 30px;
        font-size: 95px;
        opacity: 0.12;
        transform: rotate(-12deg);
        pointer-events: none;
    }

    .ff-hero-kicker {
        display: inline-block;
        padding: 7px 12px;
        border: 1px solid rgba(125, 233, 219, 0.27);
        border-radius: 999px;
        background: rgba(85, 224, 208, 0.10);
        color: #8ef1e3;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.4px;
        margin-bottom: 15px;
    }

    .ff-hero-title {
        font-family: 'Manrope', sans-serif;
        color: #ffffff;
        font-size: clamp(30px, 4vw, 46px);
        font-weight: 800;
        line-height: 1.16;
        letter-spacing: -1.8px;
        margin-bottom: 12px;
    }

    .ff-hero-title span {
        background: linear-gradient(
            90deg,
            #7cebdc,
            #83c9ff
        );
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }

    .ff-hero-subtitle {
        max-width: 650px;
        color: #dce8ed;
        font-size: 14px;
        line-height: 1.85;
        margin: 0;
    }

    .ff-hero-note {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 22px;
        color: #a8e9e0;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.2px;
    }

    .ff-hero-note span {
        display: inline-block;
        padding: 7px 11px;
        border: 1px solid rgba(124, 235, 220, 0.18);
        border-radius: 999px;
        background: rgba(85, 224, 208, 0.07);
    }

    /* SECTION HEADINGS */

    .ff-section-title {
        color: #f1f8fa;
        font-family: 'Manrope', sans-serif;
        font-size: 19px;
        font-weight: 800;
        margin: 10px 0 5px 0;
    }

    .ff-section-subtitle {
        color: #a9bac8;
        font-size: 12px;
        margin-bottom: 17px;
    }

    /* WELCOME CARD */

    .ff-welcome {
        position: relative;
        border: 1px solid rgba(85, 224, 208, 0.23);
        border-radius: 18px;
        padding: 21px 23px;
        background: linear-gradient(
            115deg,
            rgba(34, 119, 118, 0.20),
            rgba(43, 103, 148, 0.15)
        );
        color: #e4f5f4;
        font-size: 13px;
        line-height: 1.85;
        margin: 12px 0 22px 0;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.15);
        backdrop-filter: blur(15px);
    }

    .ff-welcome strong {
        color: #8ef1e3;
        font-size: 15px;
    }

    /* CHAT MESSAGE BUBBLES */

    [data-testid="stChatMessage"] {
        border: 1px solid rgba(142, 192, 206, 0.16);
        border-radius: 18px;
        background: rgba(24, 39, 53, 0.84) !important;

        padding: 16px 18px;
        margin-bottom: 15px;

        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.14);

        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);

        animation: fadeIn 0.35s ease;
    }

    /* USER MESSAGE */

    [data-testid="stChatMessage"]:has(
        [data-testid="chatAvatarIcon-user"]
    ) {
        background: linear-gradient(
            110deg,
            rgba(24, 91, 101, 0.65),
            rgba(29, 73, 100, 0.72)
        ) !important;

        border-color: rgba(85, 224, 208, 0.25);
    }

    /* ASSISTANT MESSAGE */

    [data-testid="stChatMessage"]:has(
        [data-testid="chatAvatarIcon-assistant"]
    ) {
        background: rgba(25, 38, 54, 0.88) !important;
    }

    /* CHAT TEXT CONTRAST */

    [data-testid="stChatMessage"] *,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
        color: #f1f7fa !important;
        opacity: 1 !important;
        line-height: 1.7;
    }

    [data-testid="stChatMessage"] a {
        color: #78e9dc !important;
    }

    /* CHAT INPUT */

    [data-testid="stBottom"] {
        background: rgba(8, 14, 22, 0.97) !important;
        border-top: 1px solid rgba(126, 199, 208, 0.17);
        backdrop-filter: blur(20px);
    }

    [data-testid="stChatInput"] {
        background: rgba(24, 40, 54, 0.98) !important;
        border: 1px solid rgba(85, 224, 208, 0.42) !important;
        border-radius: 17px !important;

        box-shadow:
            0 8px 30px rgba(0, 0, 0, 0.25),
            0 0 18px rgba(85, 224, 208, 0.06);

        transition: all 0.25s ease;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #63e5d5 !important;

        box-shadow:
            0 0 0 2px rgba(85, 224, 208, 0.12),
            0 8px 35px rgba(0, 0, 0, 0.28);
    }

    [data-testid="stChatInput"] textarea {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #7cebdc !important;
        opacity: 1 !important;
        font-size: 14px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #b2c4ce !important;
        -webkit-text-fill-color: #b2c4ce !important;
        opacity: 1 !important;
    }

    /* INPUT AND FILTER CONTROLS */

    [data-testid="stSelectbox"] label,
    [data-testid="stMultiSelect"] label,
    [data-testid="stSlider"] label,
    [data-testid="stNumberInput"] label {
        color: #dce9ed !important;
        font-size: 12px !important;
        font-weight: 700 !important;
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        border-radius: 11px;
        background: #172635;
        border-color: rgba(130, 190, 204, 0.22);
    }

    [data-baseweb="select"] *,
    [data-baseweb="input"] input {
        color: #f1f7fa !important;
    }

    /* BUTTONS */

    .stButton > button {
        width: 100%;
        border: 1px solid rgba(85, 224, 208, 0.25);
        border-radius: 12px;

        background: rgba(50, 139, 137, 0.12);
        color: #e3f7f4;

        font-weight: 700;
        padding: 9px 13px;

        transition: all 0.22s ease;
    }

    .stButton > button:hover {
        border-color: rgba(85, 224, 208, 0.8);
        background: rgba(56, 164, 157, 0.25);
        color: #ffffff;

        transform: translateY(-2px);

        box-shadow: 0 7px 20px rgba(50, 180, 170, 0.12);
    }

    .stButton > button:active {
        transform: scale(0.98);
    }

    /* METRICS AND ALERTS */

    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.045);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 13px;
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
    }

    /* DIVIDERS */

    hr {
        border-color: rgba(145, 197, 207, 0.14);
    }

    /* FOOTER */

    .ff-footer {
        text-align: center;
        color: #8299a8;
        font-size: 11px;
        line-height: 1.8;
        letter-spacing: 0.5px;
        padding: 12px 0 20px 0;
    }

    /* ANIMATIONS */

    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(8px);
        }

        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* MOBILE RESPONSIVENESS */

    @media (max-width: 700px) {

        .ff-hero {
            padding: 26px 22px;
            border-radius: 19px;
        }

        .ff-hero-title {
            font-size: 31px;
        }

        .ff-hero::after {
            right: 15px;
            font-size: 60px;
        }

        [data-testid="stMain"] .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }

    /* REDUCE ANIMATION FOR ACCESSIBILITY */

    @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.html("""
    <div class="ff-brand">
        <div class="ff-brand-icon">🎬</div>
        <div class="ff-brand-name">FeelFlix</div>
    </div>

    <div class="ff-sidebar-tagline">
        A little more feeling in every film.
    </div>
    """)

    st.divider()

    st.html("""
    <div class="ff-sidebar-heading">HOW IT WORKS</div>

    <div class="ff-how-card">

        <div class="ff-how-step">
            <span class="ff-step-number">1</span>
            <span>Tell us how you feel or what is on your mind.</span>
        </div>

        <div class="ff-how-step">
            <span class="ff-step-number">2</span>
            <span>Describe the movie experience you want.</span>
        </div>

        <div class="ff-how-step">
            <span class="ff-step-number">3</span>
            <span>Discover movies matched to your preferences.</span>
        </div>

    </div>
    """)

    # --------------------------------------------------
    # MOVIE FILTERS
    # --------------------------------------------------

    st.divider()

    st.html("""
    <div class="ff-sidebar-heading">
        🎯 PERSONALISE YOUR PICKS
    </div>
    """)

    language_options = {
        "Any": None,
        "English": "en",
        "Hindi": "hi",
        "Tamil": "ta",
        "Telugu": "te",
        "Malayalam": "ml",
        "Kannada": "kn",
        "Korean": "ko",
        "Japanese": "ja",
        "Spanish": "es",
        "French": "fr",
    }

    selected_language_label = st.selectbox(
        "Language",
        list(language_options.keys()),
        key="selected_language",
    )

    selected_language = language_options[
        selected_language_label
    ]

    selected_genres = st.multiselect(
        "Genres",
        [
            "action",
            "adventure",
            "animation",
            "comedy",
            "crime",
            "documentary",
            "drama",
            "family",
            "fantasy",
            "horror",
            "mystery",
            "romance",
            "science fiction",
            "thriller",
            "war",
            "western",
        ],
        key="selected_genres",
    )

    # No value argument: session state already initializes this key.
    min_rating = st.slider(
        "Minimum rating",
        min_value=0.0,
        max_value=10.0,
        step=0.5,
        key="min_rating",
    )

    # No value arguments: session state already initializes these keys.
    min_year = st.number_input(
        "From year",
        min_value=1900,
        max_value=2026,
        key="min_year",
    )

    max_year = st.number_input(
        "To year",
        min_value=1900,
        max_value=2026,
        key="max_year",
    )

    st.button(
        "↺  Clear Filters",
        use_container_width=True,
        on_click=clear_movie_filters,
    )

    # --------------------------------------------------
    # EXAMPLE PROMPTS
    # --------------------------------------------------

    st.divider()

    st.html("""
    <div class="ff-sidebar-heading">
        ✨ TRY ASKING
    </div>
    """)

    example_prompts = [
        "I had a bad day. Suggest something funny.",
        "I want a cute romantic movie.",
        "I feel sad and want something comforting.",
        "Suggest a movie that will make me cry.",
        "I want an intense thriller.",
        "Suggest an inspiring movie.",
        "I feel happy and want a feel-good movie.",
        "I am anxious and need something relaxing.",
    ]

    for index, prompt in enumerate(example_prompts):

        if st.button(
            prompt,
            key=f"example_{index}",
            use_container_width=True,
        ):
            st.session_state.selected_prompt = prompt

    # --------------------------------------------------
    # RESET CONVERSATION
    # --------------------------------------------------

    st.divider()

    if st.button(
        "🔄  Reset Conversation",
        use_container_width=True,
    ):

        try:
            reset_conversation(
                st.session_state.conversation_id
            )
        except Exception:
            st.warning(
                "Could not reset the backend conversation. "
                "The local chat will still be cleared."
            )

        st.session_state.messages = []
        st.session_state.conversation_context = {}
        st.session_state.recommendations = []
        st.session_state.conversation_id = str(uuid4())

        if "selected_prompt" in st.session_state:
            del st.session_state.selected_prompt

        st.rerun()

    st.caption("Powered by Gemini · PostgreSQL · TMDB")


# --------------------------------------------------
# HEADER / HERO
# --------------------------------------------------

st.html("""
<div class="ff-hero">

    <div class="ff-hero-kicker">
        YOUR PERSONAL MOVIE COMPANION
    </div>

    <div class="ff-hero-title">
        Every mood has a <span>movie.</span>
    </div>

    <p class="ff-hero-subtitle">
        Sometimes you need a laugh. Sometimes a little comfort.
        Sometimes a story that makes you feel everything.
        Tell FeelFlix what is on your mind and discover
        a movie that matches your moment.
    </p>

    <div class="ff-hero-note">
        ✦ Emotion-aware discovery
        &nbsp; · &nbsp;
        Personalised recommendations
        &nbsp; · &nbsp;
        Your kind of story
    </div>

</div>
""")


# --------------------------------------------------
# CHAT SECTION HEADING
# --------------------------------------------------

st.html("""
<div class="ff-section-title">
    Let’s find your next favourite
</div>

<div class="ff-section-subtitle">
    Chat naturally. FeelFlix is listening.
    Your preferences can be changed anytime.
</div>
""")


# --------------------------------------------------
# MOVIE DETAIL PAGE / CHAT VIEW
# --------------------------------------------------

if st.session_state.selected_movie_detail:

    if st.button("← Back to Chat", key="back_to_chat"):
        st.session_state.selected_movie_detail = None
        st.rerun()

    display_cinematic_movie_page(
        st.session_state.selected_movie_detail
    )

else:

    # --------------------------------------------------
    # WELCOME MESSAGE
    # --------------------------------------------------

    if not st.session_state.messages:

        st.html("""
        <div class="ff-welcome">

            <strong>👋 Welcome to FeelFlix!</strong>
            <br><br>

            I'm your personal movie companion.

            Tell me how you're feeling, what kind of story you
            want, or simply name a movie you are curious about.

            <br><br>

            💬 <strong>For example:</strong>
            <br>

            "I'm feeling sad and anxious. I want something
            comforting and hopeful."

        </div>
        """)


    # --------------------------------------------------
    # DISPLAY CHAT HISTORY
    # --------------------------------------------------

    for message in st.session_state.messages:

        display_chat_message(
            role=message["role"],
            content=message["content"],
        )

        if message.get("recommendations"):

            display_movie_cards(
                message["recommendations"]
            )


# --------------------------------------------------
# HANDLE USER INPUT
# --------------------------------------------------

selected_prompt = st.session_state.pop(
    "selected_prompt",
    None,
)

user_input = st.chat_input(
    "Message FeelFlix... Tell me how you're feeling or what movie you want."
)

if selected_prompt:
    user_input = selected_prompt


if user_input:

    user_input = user_input.strip()

    if user_input:

        # --------------------------------------------------
        # BUILD SELECTED FILTERS
        # --------------------------------------------------

        selected_filters = {}

        if selected_language:
            selected_filters["language"] = selected_language

        if selected_genres:
            selected_filters["genres"] = selected_genres

        if min_rating > 0:
            selected_filters["min_rating"] = min_rating

        if min_year > 1900:
            selected_filters["min_year"] = min_year

        if max_year < 2026:
            selected_filters["max_year"] = max_year

        # --------------------------------------------------
        # SAVE USER MESSAGE
        # --------------------------------------------------

        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })

        # --------------------------------------------------
        # DISPLAY USER MESSAGE
        # --------------------------------------------------

        with st.chat_message("user"):

            st.markdown(user_input)

        # --------------------------------------------------
        # CALL BACKEND
        # --------------------------------------------------

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Understanding your message and finding the right movies..."
                ):
                    result = send_chat_message(
                        message=user_input,
                        conversation_context=(
                            st.session_state.conversation_context
                        ),
                        limit=10,
                        selected_filters=selected_filters,
                        conversation_id=st.session_state.conversation_id,
                    )

            except Exception as error:
                import logging

                logging.exception("FeelFlix frontend chat request failed")

                st.error(f"Chat request failed: {type(error).__name__}: {error}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "The request failed. Please try again.",
                })

                result = None

                # --------------------------------------------------
            # SUCCESS RESPONSE
            # --------------------------------------------------

            if (
                result
                and isinstance(result, dict)
                and result.get("success")
            ):

                assistant_message = result.get(
                    "message",
                    "Here are your movie recommendations.",
                )

                recommendations = result.get(
                    "recommendations",
                    [],
                )

                movie_result = result.get("movie_result")

                is_direct_movie = (
                    isinstance(movie_result, dict)
                    and bool(movie_result.get("title"))
                    and not movie_result.get("multiple_matches")
                    and not recommendations
                )

                st.markdown(assistant_message)

                # Direct movie search opens the detail page.
                if is_direct_movie:
                    st.session_state.selected_movie_detail = movie_result

                # Mood-based recommendations retain existing cards.
                elif recommendations:
                    display_movie_cards(recommendations)

                # Update conversation context

                st.session_state.conversation_context = (
                    result.get(
                        "conversation_context",
                        st.session_state.conversation_context,
                    )
                )

                # Update recommendation state

                st.session_state.recommendations = (
                    recommendations
                )

                # Save assistant message

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": assistant_message,
                    "recommendations": recommendations,
                })

                if is_direct_movie:
                    st.rerun()

            # --------------------------------------------------
            # BACKEND ERROR RESPONSE
            # --------------------------------------------------

            else:

                error_message = (
                    result.get("message", "Something went wrong. Please try again.")
                    if isinstance(result, dict)
                    else "The server did not return a valid response. Please try again."
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                })


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.html("""
<div class="ff-footer">

    FEELFLIX · EMOTION-AWARE MOVIE RECOMMENDATION SYSTEM

    <br>

    Find the film that fits the feeling.

    <br>

    Made for every mood, every moment and every story.

</div>
""")
