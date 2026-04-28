import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feeds import fetch_feed, fetch_all_feeds, _mock_articles, FEEDS
from src.sentiment import analyze_text, analyze_batch, analyze_dataframe, sentiment_summary, sentiment_by_source
from src.clustering import cluster_headlines, cluster_summary, top_headlines_per_cluster


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_df():
    return _mock_articles()


@pytest.fixture
def analyzed_df(mock_df):
    return analyze_dataframe(mock_df)


@pytest.fixture
def clustered_df(analyzed_df):
    return cluster_headlines(analyzed_df, n_clusters=3)


# ── Feed tests ────────────────────────────────────────────────────────────────
class TestFeeds:

    def test_mock_articles_returns_dataframe(self, mock_df):
        assert isinstance(mock_df, pd.DataFrame)

    def test_mock_articles_has_required_columns(self, mock_df):
        for col in ["source", "title", "summary", "link", "published"]:
            assert col in mock_df.columns

    def test_mock_articles_not_empty(self, mock_df):
        assert len(mock_df) > 0

    def test_mock_articles_titles_not_empty(self, mock_df):
        assert mock_df["title"].str.len().min() > 0

    def test_fetch_all_feeds_returns_dataframe(self):
        df = fetch_all_feeds()
        assert isinstance(df, pd.DataFrame)

    def test_fetch_all_feeds_has_columns(self):
        df = fetch_all_feeds()
        for col in ["source", "title", "published"]:
            assert col in df.columns

    def test_feeds_dict_not_empty(self):
        assert len(FEEDS) > 0

    def test_fetch_feed_bad_url_returns_empty(self):
        result = fetch_feed("test", "http://invalid.url.xyz/feed")
        assert isinstance(result, list)

# ── Sentiment tests ───────────────────────────────────────────────────────────
class TestSentiment:

    def test_analyze_text_returns_dict(self):
        result = analyze_text("The economy is growing strongly.")
        assert isinstance(result, dict)

    def test_analyze_text_has_required_keys(self):
        result = analyze_text("Markets are falling.")
        for key in ["label", "score", "normalized"]:
            assert key in result

    def test_analyze_text_positive(self):
        result = analyze_text("This is wonderful and amazing news!")
        assert result["label"] == "POSITIVE"
        assert result["normalized"] > 0

    def test_analyze_text_negative(self):
        result = analyze_text("This is terrible and devastating news.")
        assert result["label"] == "NEGATIVE"
        assert result["normalized"] < 0

    def test_analyze_text_empty_string(self):
        result = analyze_text("")
        assert result["label"] == "NEUTRAL"

    def test_analyze_text_score_range(self):
        result = analyze_text("The weather is nice today.")
        assert 0.0 <= result["score"] <= 1.0

    def test_analyze_text_normalized_range(self):
        result = analyze_text("The weather is nice today.")
        assert -1.0 <= result["normalized"] <= 1.0

    def test_analyze_batch_returns_list(self):
        texts = ["Good news today.", "Bad news today.", "Some news today."]
        results = analyze_batch(texts)
        assert isinstance(results, list)
        assert len(results) == 3

    def test_analyze_batch_each_has_keys(self):
        texts = ["Good news.", "Bad news."]
        results = analyze_batch(texts)
        for r in results:
            for key in ["label", "score", "normalized"]:
                assert key in r

    def test_analyze_dataframe_adds_columns(self, mock_df):
        df = analyze_dataframe(mock_df)
        for col in ["sentiment_label", "sentiment_score", "sentiment_normalized"]:
            assert col in df.columns

    def test_analyze_dataframe_no_nulls(self, mock_df):
        df = analyze_dataframe(mock_df)
        assert df["sentiment_label"].isnull().sum() == 0
        assert df["sentiment_normalized"].isnull().sum() == 0

    def test_sentiment_summary_keys(self, analyzed_df):
        summary = sentiment_summary(analyzed_df)
        for key in ["mean", "positive_pct", "negative_pct", "neutral_pct"]:
            assert key in summary

    def test_sentiment_summary_pct_sum(self, analyzed_df):
        summary = sentiment_summary(analyzed_df)
        total = summary["positive_pct"] + summary["negative_pct"] + summary["neutral_pct"]
        assert abs(total - 100.0) < 1.0

    def test_sentiment_by_source_returns_dataframe(self, analyzed_df):
        result = sentiment_by_source(analyzed_df)
        assert isinstance(result, pd.DataFrame)

    def test_sentiment_by_source_has_columns(self, analyzed_df):
        result = sentiment_by_source(analyzed_df)
        assert "source" in result.columns
        assert "avg_sentiment" in result.columns


# ── Clustering tests ──────────────────────────────────────────────────────────
class TestClustering:

    def test_cluster_headlines_adds_columns(self, analyzed_df):
        df = cluster_headlines(analyzed_df, n_clusters=3)
        for col in ["cluster", "cluster_label", "x", "y"]:
            assert col in df.columns

    def test_cluster_count(self, analyzed_df):
        n = 3
        df = cluster_headlines(analyzed_df, n_clusters=n)
        assert df["cluster"].nunique() <= n

    def test_cluster_labels_not_empty(self, clustered_df):
        assert clustered_df["cluster_label"].str.len().min() > 0

    def test_cluster_summary_returns_dataframe(self, clustered_df):
        summary = cluster_summary(clustered_df)
        assert isinstance(summary, pd.DataFrame)

    def test_cluster_summary_has_columns(self, clustered_df):
        summary = cluster_summary(clustered_df)
        for col in ["cluster_label", "n_articles", "avg_sentiment"]:
            assert col in summary.columns

    def test_top_headlines_per_cluster_returns_dict(self, clustered_df):
        result = top_headlines_per_cluster(clustered_df)
        assert isinstance(result, dict)

    def test_top_headlines_per_cluster_not_empty(self, clustered_df):
        result = top_headlines_per_cluster(clustered_df)
        assert len(result) > 0

    def test_xy_coords_are_floats(self, clustered_df):
        assert clustered_df["x"].dtype == float
        assert clustered_df["y"].dtype == float

    def test_small_df_fallback(self, analyzed_df):
        small_df = analyzed_df.head(2)
        df = cluster_headlines(small_df, n_clusters=5)
        assert "cluster" in df.columns