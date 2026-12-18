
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
    Generate a query embedding.

    For mood-change requests, prioritize the desired viewing
    experience instead of mixing it with the user's current mood.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    text_parts = []

    if isinstance(parsed_query, dict):
        direction = str(
            parsed_query.get("emotion_direction") or ""
        ).upper()

        mapping = parsed_query.get("emotion_mapping", {})
        if not isinstance(mapping, dict):
            mapping = {}

        # Mood transformation: focus on the desired outcome.
        if direction == "CHANGE":
            recommendation_tags = mapping.get(
                "recommendation_tags", []
            )

            if isinstance(recommendation_tags, list):
                text_parts.extend(
                    str(tag).strip()
                    for tag in recommendation_tags
                    if tag and str(tag).strip()
                )

            for key in (
                "desired_emotions",
                "desired_experiences",
                "desired_experience",
                "target_emotion",
                "target_mood",
            ):
                value = parsed_query.get(key)

                if isinstance(value, list):
                    text_parts.extend(
                        str(item).strip()
                        for item in value
                        if item and str(item).strip()
                    )
                elif value and not isinstance(value, dict):
                    text_parts.append(str(value).strip())

        else:
            # Other request types retain the original query context.
            text_parts.append(user_query.strip())

            for key in (
                "current_emotion",
                "current_emotions",
                "current_mood",
                "desired_emotions",
                "desired_experiences",
                "desired_experience",
                "target_emotion",
                "target_mood",
            ):
                value = parsed_query.get(key)

                if isinstance(value, list):
                    text_parts.extend(
                        str(item) for item in value if item
                    )
                elif value:
                    text_parts.append(str(value))

            recommendation_tags = mapping.get(
                "recommendation_tags", []
            )

            if isinstance(recommendation_tags, list):
                text_parts.extend(
                    str(tag) for tag in recommendation_tags if tag
                )

    else:
        text_parts.append(user_query.strip())

    # Remove duplicates while preserving order.
    text_parts = list(dict.fromkeys(text_parts))

    combined_text = " ".join(text_parts)

    # Safe fallback if no desired tags were extracted.
    if not combined_text.strip():
        combined_text = user_query.strip()

    logger.info("Generating query embedding for %s", combined_text)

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
