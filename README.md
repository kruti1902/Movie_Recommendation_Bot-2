# Movie_Recommendation_Bot-2
# 🎬 FeelFlix — AI-Powered Movie Recommendation System

### Every mood has a movie. 🍿

FeelFlix is an AI-assisted movie recommendation system that helps users discover movies based on their emotions, moods, preferences, and natural-language queries.

Unlike traditional recommendation systems that primarily rely on genres, FeelFlix focuses on understanding how users feel and what kind of movie experience they want.

---

## ✨ Features

- Emotion-Based Recommendations:Discover movies based on emotions such as happiness, sadness, romance, heartbreak, excitement, and nostalgia.
- Natural Language Search:Find movies using everyday conversational queries.
- Mood Transformation: Discover movies that can help change or improve your mood.
- Bollywood & Hollywood Discovery: Explore movies from different film industries.
- Experience-Based Search:Find feel-good comedies, emotional dramas, intense love stories, thrillers, and more.
- Storyline-Based Recommendations: Discover movies based on preferred storylines and themes.
- Smart Filtering: Filter results by genre, language, release year, rating, and other preferences.
- Similar Movie Discovery: Find movies related to a selected movie or viewing preference.
- Conversation Context:Maintains conversational context and recommendation history.
- Semantic Search:Understands the meaning and context of natural-language queries.
- AI-Assisted Query Understanding: Uses Google Gemini to assist with query interpretation and response generation.
- TMDB Integration:Retrieves additional movie metadata through The Movie Database API.

---

## 🛠️ Technology Stack

| Category | Technology |
|:--|:--|
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | PostgreSQL |
| Vector Search | pgvector |
| Text Processing | TF-IDF |
| Nearest Neighbor Search | KNN |
| Similarity Measurement | Cosine Similarity |
| Embedding Model | Sentence Transformers |
| Machine Learning | PyTorch |
| Language Model | Google Gemini |
| Movie Metadata | TMDB API |
| Testing | pytest |
| Programming Language | Python 3.11 |

---

## 🧠 Recommendation Architecture

FeelFlix uses a hybrid recommendation pipeline that combines natural-language understanding, semantic retrieval, machine learning, filtering, and ranking.

### How the System Works

```text
                 USER QUERY
                      |
                      ▼
            QUERY UNDERSTANDING
          (Intent, Emotion, Mood,
           Genre & Preferences)
                      |
                      ▼
             EMBEDDING GENERATION
             (Sentence Transformers)
                      |
                      ▼
              MOVIE RETRIEVAL
             (PostgreSQL + pgvector)
                      |
                      ▼
              HYBRID ML RANKING
              /       |        \
             ▼        ▼         ▼
           TF-IDF    KNN    Semantic
                           Similarity
              \       |        /
                      |
                      ▼
                 FILTERING
          (Genre, Language, Year,
           Rating & Preferences)
                      |
                      ▼
              FINAL RANKING
                      |
                      ▼
             MOVIE RECOMMENDATIONS
                      |
                      ▼
             RESPONSE GENERATION
```

### Core Components

| Component | Responsibility |
|:--|:--|
| Query Parser | Identifies user intent, preferences, and movie-related requirements. |
| Emotion Extraction | Identifies emotions and desired movie experiences. |
| Sentence Transformers | Converts text queries into numerical embeddings. |
| PostgreSQL + pgvector | Retrieves relevant movie candidates using vector similarity. |
| TF-IDF | Measures text-based similarity between queries and movie information. |
| KNN | Finds movies with similar feature representations. |
| Cosine Similarity | Measures similarity between numerical vectors. |
| Filter Service | Applies user preferences and exclusion criteria. |
| Ranking Service | Scores and orders movie candidates by relevance. |
| Gemini | Assists with query understanding and response generation. |

Recommendation Approach:Gemini is not the source of the movie recommendations. The movie database and recommendation pipeline are responsible for retrieving, filtering, and ranking recommended movies. Gemini assists with language understanding and response generation.

---

## 📂 Project Structure

```text
Movie_Recommendation_Bot-2/
│
├── app/
│   ├── chatbot/
│   │   ├── chat.py
│   │   ├── conversation_context.py
│   │   └── query_parser.py
│   │
│   ├── data/
│   │   ├── data_cleaner.py
│   │   ├── data_loader.py
│   │   ├── data_merger.py
│   │   └── data_validator.py
│   │
│   ├── emotion/
│   │   ├── emotion_classifier.py
│   │   ├── emotion_extractor.py
│   │   ├── emotion_mapper.py
│   │   ├── emotion_taxonomy.py
│   │   └── mood_strategy.py
│   │
│   ├── ingestion/
│   │
│   ├── ml/
│   │   ├── hybrid_recommender.py
│   │   ├── index_manager.py
│   │   ├── knn_engine.py
│   │   ├── similarity_engine.py
│   │   └── tfidf_engine.py
│   │
│   ├── services/
│   │   ├── embedding_service.py
│   │   ├── filter_service.py
│   │   ├── movie_query_service.py
│   │   ├── ranking_service.py
│   │   ├── recommendation_service.py
│   │   ├── response_service.py
│   │   ├── retrieval_service.py
│   │   └── tmdb_service.py
│   │
│   ├── config.py
│   ├── db.py
│   ├── llm.py
│   ├── main.py
│   └── models.py
│
├── ui/
│   ├── components/
│   ├── utils/
│   └── app.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

Before installing FeelFlix, make sure you have:

- Python 3.11
- PostgreSQL
- PostgreSQL pgvector extension
- Google Gemini API key
- TMDB API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/kruti1902/Movie_Recommendation_Bot-2.git

cd Movie_Recommendation_Bot-2
```

### Step 2: Create a Virtual Environment

```bash
python3.11 -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create your local environment configuration file:

```bash
cp .env.example .env
```

Add your own API credentials and database configuration to `.env`:

```env
# Gemini Configuration
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.6-flash

# TMDB Configuration
TMDB_API_KEY=your_tmdb_api_key

# PostgreSQL Configuration
DATABASE_URL=postgresql+psycopg://username:password@host:5432/database_name

# Embedding Configuration
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Application Configuration
APP_NAME=FeelFlix
DEBUG=false
```

Security Notice: Never commit your actual `.env` file, API keys, or database credentials to GitHub.

### Step 5: Configure PostgreSQL

Create your PostgreSQL database and enable the pgvector extension:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Make sure the required database schema and movie data are prepared before running the application.

---

## 🚀 Running the Application

FeelFlix has two main application components:

- FastAPI: Handles backend APIs and recommendation processing.
- Streamlit: Provides the user-facing chat interface.

Run both services in separate terminal windows.

### 1. Start the FastAPI Backend

Activate your virtual environment and execute:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The API documentation is available at:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 2. Start the Streamlit Frontend

Open another terminal, navigate to the project directory, activate the virtual environment, and execute:

```bash
streamlit run ui/app.py
```

The Streamlit interface communicates with the FastAPI backend.

**Remote Backend Configuration:** If the backend is hosted separately, configure `FEELFLIX_API_BASE_URL` through your environment variables or Streamlit secrets.

---

## 🧪 Testing

FeelFlix includes automated tests for its major application components.

Run the complete test suite:

```bash
python -m pytest -q
```

### Test Coverage

The test suite includes:

- Natural-language query parsing
- Emotion extraction and classification
- Movie filtering
- TF-IDF processing
- KNN recommendations
- Similarity calculations
- Embedding services
- Movie retrieval
- Recommendation ranking
- API and recommendation services
- Conversation context

---

## 🔐 Environment Variables

| Variable | Description |
|:--|:--|
| `GEMINI_API_KEY` | Google Gemini API credentials |
| `GEMINI_MODEL` | Gemini model configuration |
| `TMDB_API_KEY` | TMDB API credentials |
| `DATABASE_URL` | PostgreSQL database connection string |
| `EMBEDDING_MODEL` | Sentence Transformer model |
| `APP_NAME` | Application name |
| `DEBUG` | Application debug mode |

---

## 🔒 Security and Best Practices

- Store sensitive credentials in environment variables.
- Keep `.env` excluded from Git tracking.
- Never expose API keys or database passwords.
- Do not commit local datasets, database backups, or virtual environments.
- Keep debug mode disabled in production.
- Use separate environment configurations for local development and deployment.

---

## 📌 Project Status

FeelFlix is an actively developed AI-assisted movie recommendation system.

The project brings together emotion-aware recommendations, natural-language processing, semantic search, hybrid machine learning, and conversational movie discovery.

---

<div align="center">

### 🎬 FeelFlix

Every mood has a movie.

Discover movies that match not just what you like, but how you feel.

</div>