
"""Social Hub AI Recommendation API."""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


app = FastAPI(
    title="Social Hub AI Recommendation API",
    version="0.2.1"
)


@app.get("/")
def home():
    return {
        "message": "Social Hub AI is running!",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "social-hub-ai",
        "version": app.version
    }


def require_api_key(
    x_api_key: str | None = Header(default=None)
):
    expected = os.getenv("AI_API_KEY", "")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="AI service is not configured"
        )

    if not x_api_key or x_api_key != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )


class Post(BaseModel):
    id: int
    content: str = ""
    created_at: str | None = None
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
    limit: int = Field(default=10, ge=1, le=20)
    posts: list[Post] = Field(
        default_factory=list,
        max_length=500
    )
    interactions: list[Interaction] = Field(
        default_factory=list,
        max_length=3000
    )


def age_score(value: str | None) -> float:
    if not value:
        return 0.0

    try:
        dt = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        hours = max(
            0.0,
            (
                datetime.now(timezone.utc) - dt
            ).total_seconds() / 3600
        )

        return math.exp(-hours / (24 * 7))

    except (ValueError, TypeError, OverflowError):
        return 0.0


def safe_count(value: int) -> int:
    return max(0, value)


def calculate_interest(
    history: list[Interaction],
    candidates: list[Post]
) -> list[float]:

    similarities = [0.0] * len(candidates)

    if not history or not candidates:
        return similarities

    corpus = (
        [item.content.strip() for item in history]
        + [
            post.content.strip() or "publication"
            for post in candidates
        ]
    )

    try:
        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            strip_accents="unicode",
            lowercase=True
        )

        matrix = vectorizer.fit_transform(corpus)

        history_count = len(history)

        profile = matrix[:history_count]
        candidate_matrix = matrix[history_count:]

        weights = np.asarray(
            [
                max(0.1, float(item.weight))
                if math.isfinite(float(item.weight))
                else 0.1
                for item in history
            ],
            dtype=float
        )

        user_vector = profile.multiply(
            weights[:, None]
        ).sum(axis=0)

        similarities = cosine_similarity(
            candidate_matrix,
            user_vector
        ).ravel().tolist()

    except (ValueError, TypeError, OverflowError):
        pass

    return similarities


@app.post("/recommendations")
def recommend(
    req: RecommendationRequest,
    _auth: None = Depends(require_api_key)
):

    # Exclude posts with which the user has already interacted.
    seen = {
        item.post_id
        for item in req.interactions
    }

    candidates = [
        post
        for post in req.posts
        if post.id not in seen
    ]

    if not candidates:
        return {
            "user_id": req.user_id,
            "method": "tfidf_content_based",
            "personalized": False,
            "recommendations": []
        }

    # Build the user's interest history.
    history = [
        item
        for item in req.interactions
        if item.content and item.content.strip()
    ]

    # Calculate content similarity.
    similarities = calculate_interest(
        history,
        candidates
    )

    # Calculate engagement.
    engagement_values = [
        (
            safe_count(post.reaction_count)
            + 2 * safe_count(post.comment_count)
            + 3 * safe_count(post.share_count)
        )
        for post in candidates
    ]

    max_engagement = max(
        engagement_values + [1]
    )

    ranked = []

    for index, post in enumerate(candidates):

        engagement = (
            engagement_values[index] / max_engagement
        )

        recency = age_score(post.created_at)

        interest = float(similarities[index])

        # Final recommendation score.
        score = (
            0.65 * interest
            + 0.20 * engagement
            + 0.15 * recency
        )

        ranked.append({
            "post_id": post.id,
            "score": round(score, 6),
            "signals": {
                "interest_similarity": round(interest, 6),
                "engagement": round(engagement, 6),
                "recency": round(recency, 6)
            }
        })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return {
        "user_id": req.user_id,
        "method": "tfidf_content_based",
        "personalized": bool(history),
        "weights": {
            "interest_similarity": 0.65,
            "engagement": 0.20,
            "recency": 0.15
        },
        "recommendations": ranked[:req.limit]
    }
