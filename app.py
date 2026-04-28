import pathlib
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from src.feeds import fetch_all_feeds, FEEDS
from src.sentiment import analyze_dataframe, sentiment_summary, sentiment_by_source
from src.clustering import cluster_headlines, cluster_summary, top_headlines_per_cluster

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentPulse · Live NLP Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ──────────────────────────────────────────────────────────────────
css_path = pathlib.Path("assets/style.css")
if css_path.exists():
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Theme ─────────────────────────────────────────────────────────────────────
CARD_BG    = "#12121e"
GRID_COLOR = "#1e1e30"
TEXT_COLOR = "#e8e4dc"
PURPLE     = "#7c3aed"
GREEN      = "#34d399"
RED        = "#f87171"
SLATE      = "#94a3b8"

LAYOUT = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    font=dict(family="Inter, sans-serif", color=TEXT_COLOR, size=12),
    margin=dict(l=40, r=20, t=40, b=40),
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")

    selected_sources = st.multiselect(
        "News sources",
        options=list(FEEDS.keys()),
        default=list(FEEDS.keys()),
    )
    max_articles = st.slider("Max articles per source", 5, 30, 15, step=5)
    n_clusters   = st.slider("Topic clusters", 2, 8, 4)
    show_raw     = st.checkbox("Show raw data", value=False)

    st.markdown("---")
    refresh = st.button("🔄 Refresh Headlines", use_container_width=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "df" not in st.session_state or refresh:
    with st.spinner("Fetching headlines..."):
        sources = {k: v for k, v in FEEDS.items() if k in selected_sources}
        raw_df = fetch_all_feeds(sources=sources, max_articles=max_articles)

    with st.spinner("Analyzing sentiment..."):
        df = analyze_dataframe(raw_df)

    with st.spinner("Clustering topics..."):
        df = cluster_headlines(df, n_clusters=n_clusters)

    st.session_state.df = df

df = st.session_state.df

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">SentimentPulse</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Live news sentiment · NLP-powered · Topic clustering</div>',
    unsafe_allow_html=True,
)

# ── Overview cards ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Overview</div>', unsafe_allow_html=True)

summary = sentiment_summary(df)
c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    ("Headlines",     str(len(df)),                         ""),
    ("Avg Sentiment", str(summary["mean"]),                 "positive" if summary["mean"] > 0 else "negative"),
    ("Positive",      f"{summary['positive_pct']:.1f}%",   "positive"),
    ("Negative",      f"{summary['negative_pct']:.1f}%",   "negative"),
    ("Topics",        str(df["cluster"].nunique()),         ""),
]
for col, (label, val, cls) in zip([c1, c2, c3, c4, c5], cards):
    with col:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value {cls}">{val}</div>
        </div>""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Analysis</div>', unsafe_allow_html=True)
tabs = st.tabs([
    "📰 Live Feed",
    "📊 Sentiment Breakdown",
    "🗂 Topic Clusters",
    "🌍 Source Comparison",
])

# ── Tab 1: Live Feed ──────────────────────────────────────────────────────────
with tabs[0]:
    filter_label = st.selectbox(
        "Filter by sentiment",
        ["All", "POSITIVE", "NEGATIVE"],
        key="feed_filter",
    )
    feed_df = df if filter_label == "All" else df[df["sentiment_label"] == filter_label]

    for _, row in feed_df.head(30).iterrows():
        label     = row["sentiment_label"]
        badge_cls = "badge-positive" if label == "POSITIVE" else "badge-negative"
        score     = row["sentiment_normalized"]
        st.markdown(f"""
        <div class="headline-card">
            <div class="headline-title">
                {row['title']}
                <span class="badge {badge_cls}">{label}</span>
            </div>
            <div class="headline-meta">
                {row['source']} · score: {score:.3f} · {row['cluster_label']}
            </div>
        </div>""", unsafe_allow_html=True)

# ── Tab 2: Sentiment Breakdown ────────────────────────────────────────────────
with tabs[1]:
    col1, col2 = st.columns(2)

    with col1:
        counts = df["sentiment_label"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=counts.index.tolist(),
            values=counts.values.tolist(),
            marker=dict(colors=[GREEN, RED, SLATE]),
            hole=0.5,
            textinfo="label+percent",
        ))
        fig_pie.update_layout(
            **LAYOUT,
            title=dict(text="Sentiment Distribution", font=dict(size=16)),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_hist = go.Figure(go.Histogram(
            x=df["sentiment_normalized"],
            nbinsx=20,
            marker_color=PURPLE,
            opacity=0.85,
        ))
        fig_hist.update_layout(
            **LAYOUT,
            title=dict(text="Sentiment Score Distribution", font=dict(size=16)),
        )
        fig_hist.update_xaxes(title="Normalized Score", gridcolor=GRID_COLOR)
        fig_hist.update_yaxes(title="Count", gridcolor=GRID_COLOR)
        st.plotly_chart(fig_hist, use_container_width=True)

# ── Tab 3: Topic Clusters ─────────────────────────────────────────────────────
with tabs[2]:
    col1, col2 = st.columns([2, 1])

    with col1:
        fig_scatter = px.scatter(
            df,
            x="x", y="y",
            color="cluster_label",
            hover_data=["title", "source", "sentiment_label"],
            color_discrete_sequence=px.colors.qualitative.Vivid,
            opacity=0.8,
        )
        fig_scatter.update_traces(marker=dict(size=8))
        fig_scatter.update_layout(
            **LAYOUT,
            title=dict(text="Topic Cluster Map (TF-IDF + SVD)", font=dict(size=16)),
            legend=dict(bgcolor=CARD_BG, bordercolor=GRID_COLOR),
            height=450,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        summary_df = cluster_summary(df)
        if not summary_df.empty:
            st.markdown("**Cluster Summary**")
            st.dataframe(
                summary_df[["cluster_label", "n_articles", "avg_sentiment"]],
                use_container_width=True,
                height=350,
            )

    st.markdown("**Top Headlines per Topic**")
    top = top_headlines_per_cluster(df, n=3)
    for cluster_label, headlines in top.items():
        with st.expander(f"📌 {cluster_label}"):
            for h in headlines:
                badge_cls = "badge-positive" if h["sentiment_label"] == "POSITIVE" else "badge-negative"
                st.markdown(f"""
                <div class="headline-card">
                    <div class="headline-title">
                        {h['title']}
                        <span class="badge {badge_cls}">{h['sentiment_label']}</span>
                    </div>
                    <div class="headline-meta">{h['source']} · score: {h['sentiment_normalized']:.3f}</div>
                </div>""", unsafe_allow_html=True)

# ── Tab 4: Source Comparison ──────────────────────────────────────────────────
with tabs[3]:
    source_df = sentiment_by_source(df)

    if not source_df.empty:
        col1, col2 = st.columns(2)

        with col1:
            colors = [GREEN if v > 0 else RED for v in source_df["avg_sentiment"]]
            fig_bar = go.Figure(go.Bar(
                x=source_df["avg_sentiment"],
                y=source_df["source"],
                orientation="h",
                marker_color=colors,
                opacity=0.85,
                text=source_df["avg_sentiment"].round(3),
                textposition="outside",
            ))
            fig_bar.update_layout(
                **LAYOUT,
                title=dict(text="Avg Sentiment by Source", font=dict(size=16)),
                height=350,
            )
            fig_bar.update_xaxes(title="Avg Sentiment Score", gridcolor=GRID_COLOR)
            fig_bar.update_yaxes(gridcolor=GRID_COLOR)
            st.plotly_chart(fig_bar, use_container_width=True)

        with col2:
            fig_vol = go.Figure(go.Bar(
                x=source_df["n_articles"],
                y=source_df["source"],
                orientation="h",
                marker_color=PURPLE,
                opacity=0.85,
                text=source_df["n_articles"],
                textposition="outside",
            ))
            fig_vol.update_layout(
                **LAYOUT,
                title=dict(text="Article Volume by Source", font=dict(size=16)),
                height=350,
            )
            fig_vol.update_xaxes(title="Number of Articles", gridcolor=GRID_COLOR)
            fig_vol.update_yaxes(gridcolor=GRID_COLOR)
            st.plotly_chart(fig_vol, use_container_width=True)

# ── Raw data ──────────────────────────────────────────────────────────────────
if show_raw:
    st.markdown('<div class="section-header">Raw Data</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=350)