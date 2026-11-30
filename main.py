"""Social Hub AI recommendation API (stateless, InfinityFree-compatible)."""
from __future__ import annotations
import math, os
from datetime import datetime, timezone
from typing import Any
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI(title="Social Hub AI Recommendation API", version="0.2.0")
@app.get("/")
def home():
    return {
        "message": "Social Hub AI is running!",
        "docs": "/docs",
        "health": "/health"
    }

def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("AI_API_KEY", "")
    if not expected:
        raise HTTPException(status_code=503, detail="AI service is not configured")
    if not x_api_key or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")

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
    posts: list[Post] = Field(default_factory=list, max_length=500)
    interactions: list[Interaction] = Field(default_factory=list, max_length=3000)

@app.get("/health")
def health():
    return {"status": "ok", "service": "social-hub-ai", "version": app.version}

def age_score(value: str | None) -> float:
    if not value: return 0.0
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
        hours = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600)
        return math.exp(-hours / (24 * 7))
    except (ValueError, TypeError):
        return 0.0

@app.post("/recommendations")
def recommend(req: RecommendationRequest, _auth: None = Depends(require_api_key)):
    seen = {x.post_id for x in req.interactions}
    candidates = [p for p in req.posts if p.id not in seen]
    if not candidates:
        return {"user_id": req.user_id, "method": "tfidf_content_based", "recommendations": []}

    history = [x for x in req.interactions if x.content.strip()]
    similarities = [0.0] * len(candidates)
    if history:
        corpus = [x.content for x in history] + [(p.content.strip() or "publication") for p in candidates]
        try:
            vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), strip_accents="unicode", lowercase=True)
            matrix = vectorizer.fit_transform(corpus)
            profile = matrix[:len(history)]
            candidate_matrix = matrix[len(history):]
            weights = np.asarray([max(0.1, x.weight) for x in history], dtype=float)
            user_vector = profile.multiply(weights[:, None]).sum(axis=0)
            similarities = cosine_similarity(candidate_matrix, user_vector).ravel().tolist()
        except ValueError:
            pass

    max_engagement = max([p.reaction_count + 2*p.comment_count + 3*p.share_count for p in candidates] + [1])
    ranked = []
    for i, p in enumerate(candidates):
        engagement = (p.reaction_count + 2*p.comment_count + 3*p.share_count) / max_engagement
        recency = age_score(p.created_at)
        interest = float(similarities[i])
        score = 0.65*interest + 0.20*engagement + 0.15*recency
        ranked.append({"post_id": p.id, "score": round(score, 6), "signals": {
            "interest_similarity": round(interest, 6), "engagement": round(engagement, 6), "recency": round(recency, 6)}})
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return {"user_id": req.user_id, "method": "tfidf_content_based", "personalized": bool(history),
            "weights": {"interest_similarity": 0.65, "engagement": 0.20, "recency": 0.15},
            "recommendations": ranked[:req.limit]}
