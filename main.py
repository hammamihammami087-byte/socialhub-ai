
"""
Social Hub AI Recommendation API
Version: 0.2.0
TF-IDF Content-Based Recommendation System
"""

import os
import hmac
from typing import Optional

import numpy as np

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix


# ==========================================
# APPLICATION
# ==========================================

app = FastAPI(
    title="Social Hub AI Recommendation API",
    version="0.2.0",
)


# ==========================================
# CONFIGURATION
# ==========================================

API_KEY = os.getenv("AI_API_KEY", "").strip()


# ==========================================
# DATA MODELS
# ==========================================

class Post(BaseModel):
    id: int
    content: str = ""
    created_at: str = ""
    reaction_count: int = 0
    comment_count: int = 0
    share_count: int = 0


class Interaction(BaseModel):
    post_id: int
    content: str = ""
    interaction_type: str = ""
    weight: float = 1.0


class RecommendationRequest(BaseModel):
    user_id: int
    limit: int = Field(default=10, ge=1, le=100)
    posts: list[Post] = Field(default_factory=list)
    interactions: list[Interaction] = Field(default_factory=list)


# ==========================================
# API KEY SECURITY
# ==========================================

def verify_api_key(x_api_key: Optional[str]):

    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API key is not configured on the server"
        )

    if not x_api_key or not hmac.compare_digest(
        x_api_key, API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key"
        )


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "social-hub-ai",
        "version": "0.2.0"
    }


# ==========================================
# INTERACTION WEIGHTS
# ==========================================

def get_interaction_weight(interaction: Interaction):

    interaction_type = interaction.interaction_type.lower()

    default_weights = {
        "like": 1.0,
        "comment": 2.0,
        "share": 3.0,
        "save": 2.5,
        "view": 0.3,
    }

    default = default_weights.get(interaction_type, 1.0)

    return max(0.0, interaction.weight * default)


# ==========================================
# RECOMMENDATION ENGINE
# ==========================================

@app.post("/recommendations")
def recommend(
    request: RecommendationRequest,
    x_api_key: Optional[str] = Header(
        default=None,
        alias="x-api-key"
    )
):

    # Security
    verify_api_key(x_api_key)

    posts = request.posts
    interactions = request.interactions

    # No posts
    if not posts:
        return {
            "user_id": request.user_id,
            "method": "tfidf_content_based",
            "recommendations": []
        }

    # --------------------------------------
    # Remove empty posts
    # --------------------------------------

    valid_posts = [
        post for post in posts
        if post.content.strip()
    ]

    if not valid_posts:
        return {
            "user_id": request.user_id,
            "method": "tfidf_content_based",
            "recommendations": []
        }

    # --------------------------------------
    # TF-IDF DOCUMENTS
    # --------------------------------------

    post_contents = [
        post.content for post in valid_posts
    ]

    interaction_contents = [
        interaction.content
        for interaction in interactions
        if interaction.content.strip()
    ]

    documents = post_contents + interaction_contents

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=None,
        ngram_range=(1, 2),
        max_features=5000
    )

    try:
        vectorizer.fit(documents)

        candidate_matrix = vectorizer.transform(
            post_contents
        )

    except ValueError:
        return {
            "user_id": request.user_id,
            "method": "tfidf_content_based",
            "recommendations": []
        }

    # --------------------------------------
    # USER PROFILE
    # --------------------------------------

    interacted_ids = {
        interaction.post_id
        for interaction in interactions
    }

    if interactions:

        interaction_vectors = vectorizer.transform([
            interaction.content
            for interaction in interactions
        ])

        weights = np.asarray([
            get_interaction_weight(interaction)
            for interaction in interactions
        ], dtype=float)

        # Sparse matrix multiplication.
        # Avoid numpy.matrix completely.

        user_profile = (
            interaction_vectors.T @ weights
        )

        user_profile = np.asarray(
            user_profile
        ).reshape(1, -1)

        user_vector = csr_matrix(user_profile)

        # ----------------------------------
        # COSINE SIMILARITY
        # ----------------------------------

        similarities = cosine_similarity(
            candidate_matrix,
            user_vector
        ).ravel().tolist()

    else:

        similarities = [0.0] * len(valid_posts)

    # --------------------------------------
    # RANKING
    # --------------------------------------

    results = []

    for index, post in enumerate(valid_posts):

        # Do not recommend already interacted posts
        if post.id in interacted_ids:
            continue

        similarity = float(similarities[index])

        # Engagement score
        popularity = (
            post.reaction_count * 1.0
            + post.comment_count * 2.0
            + post.share_count * 3.0
        )

        # Final score
        final_score = (
            similarity * 0.85
            + (popularity / (popularity + 10.0)) * 0.15
        )

        results.append({
            "id": post.id,
            "content": post.content,
            "created_at": post.created_at,
            "reaction_count": post.reaction_count,
            "comment_count": post.comment_count,
            "share_count": post.share_count,
            "similarity": round(similarity, 4),
            "score": round(final_score, 4)
        })

    # --------------------------------------
    # SORT RECOMMENDATIONS
    # --------------------------------------

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    recommendations = results[:request.limit]

    # --------------------------------------
    # RESPONSE
    # --------------------------------------

    return {
        "user_id": request.user_id,
        "method": "tfidf_content_based",
        "recommendations": recommendations
    }
