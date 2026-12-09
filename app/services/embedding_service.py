
"""
FeelFlix - Embedding Service

Generates text embeddings for user queries and movies.
"""

import logging

from app.ingestion.embedding_ingestion import get_embedding_model


logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EMBEDDING_DIMENSION = 384


# --------------------------------------------------
# GENERATE TEXT EMBEDDING
# --------------------------------------------------

def generate_embedding(text):
    """
    Convert text into a normalized 384-dimensional vector.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Embedding text cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        text.strip(),
        normalize_embeddings=True
    )

    vector = embedding.tolist()

    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"received {len(vector)}."
        )

    return vector


# --------------------------------------------------
# GENERATE USER QUERY EMBEDDING
# --------------------------------------------------

def generate_query_embedding(user_query, parsed_query=None):
    """
    Generate an embedding using the user's request
    and extracted emotional preferences.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    text_parts = [user_query.strip()]

    if isinstance(parsed_query, dict):

        # Include current and desired emotional information.
        emotion_fields = [
            "current_emotion",
            "current_emotions",
            "current_mood",
            "desired_emotions",
            "desired_experiences",
            "desired_experience",
            "target_emotion",
            "target_mood",
            "emotion_direction",
        ]

        for key in emotion_fields:
            value = parsed_query.get(key)

            if isinstance(value, list):
                text_parts.extend(
                    str(item) for item in value if item
                )
            elif value:
                text_parts.append(str(value))

        # Preserve existing emotion mapping support.
        mapping = parsed_query.get("emotion_mapping", {})

        if not isinstance(mapping, dict):
            mapping = {}

        for value in mapping.values():
            if isinstance(value, list):
                text_parts.extend(
                    str(item) for item in value if item
                )
            elif isinstance(value, str) and value.strip():
                text_parts.append(value)

    # Remove duplicate text while preserving order.
    text_parts = list(dict.fromkeys(text_parts))

    combined_text = " ".join(text_parts)

    return generate_embedding(combined_text)


# --------------------------------------------------
# GENERATE MOVIE EMBEDDING
# --------------------------------------------------

def generate_movie_text_embedding(movie_text):
    """
    Generate an embedding for movie information.
    """

    return generate_embedding(movie_text)


# --------------------------------------------------
# EMBEDDING SIMILARITY
# --------------------------------------------------

def calculate_cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two vectors.
    """

    if len(vector_a) != EMBEDDING_DIMENSION:
        raise ValueError("Invalid first embedding dimension.")

    if len(vector_b) != EMBEDDING_DIMENSION:
        raise ValueError("Invalid second embedding dimension.")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = sum(a * a for a in vector_a) ** 0.5
    norm_b = sum(b * b for b in vector_b) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# --------------------------------------------------
# TEST EMBEDDING SERVICE
# --------------------------------------------------

if __name__ == "__main__":

    sample_text = (
        "I want a comforting romantic movie "
        "with a happy ending."
    )

    embedding = generate_embedding(sample_text)

    print("\n========== EMBEDDING SERVICE TEST ==========")
    print("Input:", sample_text)
    print("Embedding dimensions:", len(embedding))
    print("First five values:", embedding[:5])
    print("============================================")
