from __future__ import annotations
from fastapi import FastAPI
from fastapi import UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import json
import pandas as pd, io, numpy as np, logging, time
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Dict
import numpy as np, os

logger = logging.getLogger("uvicorn.error")

APP = FastAPI(title="Indie Churn API", version="0.1.0")
USE_FAKE = os.getenv("USE_FAKE_MODELS", "true").lower() == "true"
ART = Path("artifacts")

APP.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not USE_FAKE:
    import joblib, json
    ENG_MODEL = joblib.load("models/engagement_xgb.joblib")
    ENG_FEATS  = json.loads(open("models/engagement_features.json").read())  # list of feature names in TRAINING ORDER
    SENT_MODEL = joblib.load("models/sentiment_lr.joblib")
    SENT_VEC   = joblib.load("models/sentiment_vectorizer.joblib")

class HybridPayload(BaseModel):
    player_id: str
    features: Dict[str, float]
    review_text: str = Field(min_length=5)

def fake_engagement_prob(feats: Dict[str, float]) -> float:
    keys = [
        "playtime_forever_min","playtime_last2w_min","playtime_at_review_min",
        "num_games_owned","num_reviews_written","ratio_last2w_total","ratio_atreview_total"
    ]
    w = np.array([-0.001, -0.005, -0.002, 0.0002, 0.0005, -0.30, -0.20])
    x = np.array([feats.get(k, 0.0) for k in keys], dtype=float)
    z = float(x.dot(w) + 0.5)   # bias
    return float(1/(1+np.exp(-z)))

def fake_sentiment_prob(text: str) -> float:
    neg = ["bug","crash","lag","boring","refund","grind","paywall","bad","broken","unplayable"]
    base = 0.3 + 0.07 * sum(word in text.lower() for word in neg)
    return float(max(0.0, min(1.0, base)))

@APP.get("/health")
def health():
    return {"status": "ok", "fake_models": USE_FAKE}

@APP.post("/predict/hybrid")
def predict_hybrid(payload: HybridPayload):
    w_e, w_s = 0.5, 0.5
    p_e = fake_engagement_prob(payload.features)
    p_s = fake_sentiment_prob(payload.review_text)
    p_h = w_e*p_e + w_s*p_s
    return {
        "player_id": payload.player_id,
        "p_churn_hybrid": p_h,
        "components": {
            "p_engagement": p_e, "p_sentiment": p_s,
            "weights": {"eng": w_e, "sent": w_s}
        },
        "predicted_label": int(p_h >= 0.5)
    }

CSV_COLS = [
    "player_id","review_text",
    "playtime_forever_min","playtime_last2w_min","playtime_at_review_min",
    "num_games_owned","num_reviews_written",
    "ratio_last2w_total","ratio_atreview_total"
]

def _safe_num(x: float) -> float:
    return float(np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0))

@APP.post("/batch/hybrid")
async def batch_hybrid(file: UploadFile = File(...)):
    t0 = time.time()
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a .csv file.")
    raw = await file.read()
    logger.info(f"/batch/hybrid: received bytes={len(raw)} name={file.filename}")

    # Robust CSV read
    try:
        text = raw.decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(text))
        logger.info(f"/batch/hybrid: parsed csv shape={df.shape}")
    except Exception as e:
        logger.exception("/batch/hybrid: CSV read error")
        raise HTTPException(400, f"CSV read error: {e}")

    if df.empty:
        return {"n": 0, "items": [], "elapsed_ms": int((time.time()-t0)*1000)}

    # Ensure columns; default missing to NaN for now
    for col in CSV_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Coerce numeric cols and recompute ratios deterministically
    num_cols = [
        "playtime_forever_min","playtime_last2w_min","playtime_at_review_min",
        "num_games_owned","num_reviews_written",
        "ratio_last2w_total","ratio_atreview_total"
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    denom = df["playtime_forever_min"].replace(0, np.nan)
    df["ratio_last2w_total"]   = (df["playtime_last2w_min"]    / denom).fillna(0)
    df["ratio_atreview_total"] = (df["playtime_at_review_min"] / denom).fillna(0)

    items = []
    for _, r in df.iterrows():
        # Build features dict
        feats = {
            "playtime_forever_min": float(r["playtime_forever_min"]),
            "playtime_last2w_min": float(r["playtime_last2w_min"]),
            "playtime_at_review_min": float(r["playtime_at_review_min"]),
            "num_games_owned": float(r["num_games_owned"]),
            "num_reviews_written": float(r["num_reviews_written"]),
            "ratio_last2w_total": float(r["ratio_last2w_total"]),
            "ratio_atreview_total": float(r["ratio_atreview_total"]),
        }

        if USE_FAKE:
            p_e = fake_engagement_prob(feats)
            p_s = fake_sentiment_prob(str(r.get("review_text", "")))
        else:
            # Real engagement model: respect training feature ORDER
            x = np.array([[feats.get(f, 0.0) for f in ENG_FEATS]], dtype=float)
            p_e = float(ENG_MODEL.predict_proba(x)[:, 1][0])

            # Real sentiment model
            text = str(r.get("review_text", ""))
            Xs = SENT_VEC.transform([text])
            p_s = float(SENT_MODEL.predict_proba(Xs)[:, 1][0])

        # Sanitize outputs for JSON
        p_e = _safe_num(p_e)
        p_s = _safe_num(p_s)
        p_h = _safe_num(0.5 * p_e + 0.5 * p_s)

        items.append({
            "player_id": str(r.get("player_id","")),
            "p_engagement": p_e,
            "p_sentiment": p_s,
            "p_hybrid": p_h,
            "predicted_label": int(p_h >= 0.5),
        })

    elapsed = int((time.time() - t0) * 1000)
    logger.info(f"/batch/hybrid: scored n={len(items)} rows in {elapsed} ms (fake={USE_FAKE})")
    return {"n": len(items), "items": items, "elapsed_ms": elapsed}

@APP.get("/metrics")
def get_metrics():
    out = {
        "sentiment": {"roc_auc": 0.68, "pr_auc": 0.45, "f1": 0.38},
        "engagement": {"roc_auc": 0.77, "pr_auc": 0.57, "f1": 0.52},
        "hybrid": {"roc_auc": 0.95, "pr_auc": 0.56, "f1": 0.54}
    }
    try:
        if (ART / "eval_sentiment.json").exists():
            out["sentiment"] = json.loads((ART/"eval_sentiment.json").read_text()).get("tuned") \
                               or json.loads((ART/"eval_sentiment.json").read_text()).get("default") \
                               or out["sentiment"]
        if (ART / "eval_engagement.json").exists():
            out["engagement"] = json.loads((ART/"eval_engagement.json").read_text()).get("tuned") \
                                or json.loads((ART/"eval_engagement.json").read_text()).get("default") \
                                or out["engagement"]
        if (ART / "eval_hybrid.json").exists():
            out["hybrid"] = json.loads((ART/"eval_hybrid.json").read_text()).get("chosen") or out["hybrid"]
    except Exception:
        pass
    return out