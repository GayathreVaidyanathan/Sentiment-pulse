import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_N_CLUSTERS = 5
DEFAULT_N_COMPONENTS = 2


# ── Topic clustering ──────────────────────────────────────────────────────────
def cluster_headlines(
    df: pd.DataFrame,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    n_components: int = DEFAULT_N_COMPONENTS,
) -> pd.DataFrame:
    """
    Cluster headlines using TF-IDF + KMeans.
    Adds 'cluster', 'cluster_label', 'x', 'y' columns to dataframe.
    """
    df = df.copy()

    if len(df) < n_clusters:
        df["cluster"]       = 0
        df["cluster_label"] = "General"
        df["x"]             = 0.0
        df["y"]             = 0.0
        return df

    texts = df["title"].fillna("").tolist()

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words="english",
        ngram_range=(1, 2),
    )
    X = vectorizer.fit_transform(texts)

    # KMeans clustering
    n_clusters = min(n_clusters, len(df))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X)

    # 2D projection for scatter plot
    n_components = min(n_components, X.shape[1], X.shape[0])
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    coords = svd.fit_transform(X)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1] if n_components > 1 else 0.0

    # Cluster labels from top TF-IDF terms
    cluster_labels = _get_cluster_labels(vectorizer, kmeans, n_clusters)
    df["cluster_label"] = df["cluster"].map(cluster_labels)

    return df


def _get_cluster_labels(
    vectorizer: TfidfVectorizer,
    kmeans: KMeans,
    n_clusters: int,
    top_n: int = 3,
) -> dict:
    """Extract top TF-IDF terms per cluster as human-readable labels."""
    terms = vectorizer.get_feature_names_out()
    labels = {}
    for i in range(n_clusters):
        center = kmeans.cluster_centers_[i]
        top_indices = center.argsort()[-top_n:][::-1]
        top_terms = [terms[idx] for idx in top_indices]
        labels[i] = " · ".join(top_terms).title()
    return labels


# ── Cluster summary ───────────────────────────────────────────────────────────
def cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize clusters — size, avg sentiment, top label.
    Requires 'cluster', 'cluster_label', 'sentiment_normalized' columns.
    """
    if "cluster" not in df.columns or len(df) == 0:
        return pd.DataFrame()

    summary = (
        df.groupby(["cluster", "cluster_label"])
        .agg(
            n_articles=("title", "count"),
            avg_sentiment=("sentiment_normalized", "mean"),
        )
        .reset_index()
        .sort_values("n_articles", ascending=False)
    )
    summary["avg_sentiment"] = summary["avg_sentiment"].round(3)
    return summary


# ── Top headlines per cluster ─────────────────────────────────────────────────
def top_headlines_per_cluster(df: pd.DataFrame, n: int = 3) -> dict:
    """Return top n headlines per cluster sorted by sentiment score."""
    if "cluster" not in df.columns or len(df) == 0:
        return {}

    result = {}
    for cluster_id in df["cluster"].unique():
        cluster_df = df[df["cluster"] == cluster_id]
        label = cluster_df["cluster_label"].iloc[0]
        top = (
            cluster_df.sort_values("sentiment_normalized", ascending=False)
            .head(n)[["title", "source", "sentiment_label", "sentiment_normalized"]]
            .to_dict("records")
        )
        result[label] = top
    return result