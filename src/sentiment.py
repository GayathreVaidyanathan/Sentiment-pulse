import pandas as pd
import numpy as np
from transformers import pipeline


# ── Sentiment pipeline ────────────────────────────────────────────────────────
_sentiment_pipeline = None


def get_pipeline():
    """Load sentiment pipeline once and cache it."""
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
            max_length=512,
        )
    return _sentiment_pipeline


# ── Single prediction ─────────────────────────────────────────────────────────
def analyze_text(text: str) -> dict:
    """
    Analyze sentiment of a single text string.
    Returns dict with label, score, and normalized score (-1 to 1).
    """
    if not text or len(text.strip()) < 3:
        return {"label": "NEUTRAL", "score": 0.5, "normalized": 0.0}

    try:
        pipe = get_pipeline()
        result = pipe(text[:512])[0]
        label = result["label"]
        score = result["score"]
        normalized = score if label == "POSITIVE" else -score
        return {
            "label":      label,
            "score":      round(score, 4),
            "normalized": round(normalized, 4),
        }
    except Exception:
        return {"label": "NEUTRAL", "score": 0.5, "normalized": 0.0}


# ── Batch prediction ──────────────────────────────────────────────────────────
def analyze_batch(texts: list[str], batch_size: int = 16) -> list[dict]:
    """Analyze sentiment for a list of texts in batches."""
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        for text in batch:
            results.append(analyze_text(text))
    return results


# ── Analyze dataframe ─────────────────────────────────────────────────────────
def analyze_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add sentiment columns to a dataframe that has a 'title' column.
    Adds: sentiment_label, sentiment_score, sentiment_normalized.
    """
    df = df.copy()
    texts = df["title"].fillna("").tolist()
    results = analyze_batch(texts)

    df["sentiment_label"]      = [r["label"]      for r in results]
    df["sentiment_score"]      = [r["score"]       for r in results]
    df["sentiment_normalized"] = [r["normalized"]  for r in results]

    return df


# ── Aggregate stats ───────────────────────────────────────────────────────────
def sentiment_summary(df: pd.DataFrame) -> dict:
    """Compute overall sentiment statistics from analyzed dataframe."""
    if "sentiment_normalized" not in df.columns or len(df) == 0:
        return {"mean": 0.0, "positive_pct": 0.0, "negative_pct": 0.0, "neutral_pct": 0.0}

    mean_score   = df["sentiment_normalized"].mean()
    positive_pct = (df["sentiment_label"] == "POSITIVE").sum() / len(df) * 100
    negative_pct = (df["sentiment_label"] == "NEGATIVE").sum() / len(df) * 100
    neutral_pct  = 100 - positive_pct - negative_pct

    return {
        "mean":         round(mean_score, 3),
        "positive_pct": round(positive_pct, 1),
        "negative_pct": round(negative_pct, 1),
        "neutral_pct":  round(neutral_pct, 1),
    }


def sentiment_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean sentiment score grouped by source."""
    if "sentiment_normalized" not in df.columns or len(df) == 0:
        return pd.DataFrame()
    return (
        df.groupby("source")["sentiment_normalized"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "avg_sentiment", "count": "n_articles"})
        .reset_index()
        .sort_values("avg_sentiment", ascending=False)
    )