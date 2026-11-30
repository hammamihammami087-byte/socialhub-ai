
"""
Social Hub AI Recommendation API
Version: 0.2.0
Content-Based Recommendations using TF-IDF
"""

import os
import hmac
from typing import Optional

import numpy as np

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# APPLICATION
# ==================================================

app = FastAPI(
    title="Social Hub AI Recommendation API",
    version="0.2.0"
)


# ==================================================
# CONFIGURATION
# ==================================================

API_KEY = os.getenv("AI_API_KEY", "").strip()


# ==================================================
# DATA MODELS
# ==================================================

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


# ==================================================
# API KEY VALIDATION
# ==================================================

def verify_api_key(x_api_key: Optional[str]):

    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API key is not configured"
        )

    if not x_api_key or not hmac.compare_digest(
        x_api_key, API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "social-hub-ai",
        "version": "0.2.0"
    }


# ==================================================
# INTERACTION WEIGHTS
# ==================================================

def get_interaction_weight(interaction: Interaction):

    weights = {
        "like": 1.0,
        "comment": 2.0,
        "share": 3.0,
        "save": 2.5,
        "view": 0.3
    }

    interaction_type = interaction.interaction_type.lower()

    base_weight = weights.get(interaction_type, 1.0)

    return max(0.0, base_weight * interaction.weight)


# ==================================================
# RECOMMENDATION ENGINE
# ==================================================

@app.post("/recommendations")
def recommend(
    request: RecommendationRequest,
    x_api_key: Optional[str] = Header(
        default=None,
        alias="x-api-key"
    )
):

    # 1. Verify API key
    verify_api_key(x_api_key)

    posts = request.posts
    interactions = request.interactions

    # 2. Empty posts
    if not posts:
        return {
            "user_id": request.user_id,
            "method": "tfidf_content_based",
            "recommendations": []
        }

    # 3. Remove empty posts
    valid_posts = [
        post for post in posts
        if post.content and post.content.strip()
    ]

    if not valid_posts:
        return {
            "user_id": request.user_id,
            "method": "tfidf_content_based",
            "recommendations": []
        }

    # 4. Prepare documents
    post_contents = [
        post.content for post in valid_posts
    ]

    interaction_contents = [
        interaction.content
        for interaction in interactions
        if interaction.content and interaction.content.strip()
    ]

    documents = post_contents + interaction_contents

    # 5. TF-IDF
    vectorizer = TfidfVectorizer(
        lowercase=True,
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

    # 6. Identify interacted posts
    interacted_ids = {
        interaction.post_id
        for interaction in interactions
    }

    # 7. Build user profile
    if interactions:

        valid_interactions = [
            interaction for interaction in interactions
            if interaction.content and interaction.content.strip()
        ]

        if valid_interactions:

            interaction_vectors = vectorizer.transform([
                interaction.content
                for interaction in valid_interactions
            ])

            interaction_weights = np.asarray([
                get_interaction_weight(interaction)
                for interaction in valid_interactions
            ], dtype=float)

            # Sparse matrix multiplication:
            # Result remains sparse, never np.matrix.
            user_vector = (
                interaction_vectors.T @ interaction_weights
            ).T.tocsr()

            # 8. Calculate cosine similarity
            similarities = cosine_similarity(
                candidate_matrix,
                user_vector
            ).ravel().tolist()

        else:
            similarities = [0.0] * len(valid_posts)

    else:
        similarities = [0.0] * len(valid_posts)

    # 9. Calculate recommendation scores
    results = []

    for index, post in enumerate(valid_posts):

        # Exclude posts already interacted with
        if post.id in interacted_ids:
            continue

        similarity = float(similarities[index])

        popularity = (
            max(0, post.reaction_count) * 1.0
            + max(0, post.comment_count) * 2.0
            + max(0, post.share_count) * 3.0
        )

        popularity_score = (
            popularity / (popularity + 10.0)
            if popularity > 0
            else 0.0
        )

        final_score = (
            similarity * 0.85
            + popularity_score * 0.15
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

    # 10. Sort by score
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # 11. Limit results
    recommendations = results[:request.limit]

    # 12. Return response
    return {
        "user_id": request.user_id,
        "method": "tfidf_content_based",
        "recommendations": recommendations
    }
