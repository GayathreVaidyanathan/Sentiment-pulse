import feedparser
import pandas as pd
from datetime import datetime


# ── RSS Feed Sources ──────────────────────────────────────────────────────────
FEEDS = {
    "BBC News":       "http://feeds.bbci.co.uk/news/rss.xml",
    "Reuters":        "https://feeds.reuters.com/reuters/topNews",
    "TechCrunch":     "https://techcrunch.com/feed/",
    "Al Jazeera":     "https://www.aljazeera.com/xml/rss/all.xml",
    "The Guardian":   "https://www.theguardian.com/world/rss",
}


# ── Fetch single feed ─────────────────────────────────────────────────────────
def fetch_feed(source: str, url: str, max_articles: int = 20) -> list[dict]:
    """Fetch and parse a single RSS feed. Returns list of article dicts."""
    try:
        parsed = feedparser.parse(url)
        articles = []
        for entry in parsed.entries[:max_articles]:
            articles.append({
                "source":    source,
                "title":     entry.get("title", "").strip(),
                "summary":   entry.get("summary", "").strip(),
                "link":      entry.get("link", ""),
                "published": _parse_date(entry),
            })
        return articles
    except Exception:
        return []


def _parse_date(entry) -> datetime:
    """Parse published date from feed entry."""
    try:
        import time
        t = entry.get("published_parsed") or entry.get("updated_parsed")
        if t:
            return datetime(*t[:6])
    except Exception:
        pass
    return datetime.now()


# ── Fetch all feeds ───────────────────────────────────────────────────────────
def fetch_all_feeds(
    sources: dict = None,
    max_articles: int = 20,
) -> pd.DataFrame:
    """
    Fetch all RSS feeds and return a combined dataframe.
    Falls back to mock data if all feeds fail.
    """
    sources = sources or FEEDS
    all_articles = []

    for source, url in sources.items():
        articles = fetch_feed(source, url, max_articles)
        all_articles.extend(articles)

    if not all_articles:
        return _mock_articles()

    df = pd.DataFrame(all_articles)
    df = df[df["title"].str.len() > 5].reset_index(drop=True)
    df = df.sort_values("published", ascending=False).reset_index(drop=True)
    return df


# ── Mock data fallback ────────────────────────────────────────────────────────
def _mock_articles() -> pd.DataFrame:
    """Return mock articles when feeds are unavailable (e.g. no internet)."""
    articles = [
        {"source": "BBC News",     "title": "Global markets rise on positive economic data",       "summary": "Stock markets across the world saw gains today.", "link": "", "published": datetime.now()},
        {"source": "Reuters",      "title": "Tech layoffs continue as companies restructure",       "summary": "Several major tech firms announced job cuts.",      "link": "", "published": datetime.now()},
        {"source": "TechCrunch",   "title": "New AI model breaks performance records",              "summary": "A new large language model has set benchmarks.",    "link": "", "published": datetime.now()},
        {"source": "Al Jazeera",   "title": "Peace talks resume in conflict-hit region",           "summary": "Diplomatic efforts are underway.",                  "link": "", "published": datetime.now()},
        {"source": "The Guardian", "title": "Climate summit reaches historic agreement",            "summary": "World leaders agreed on new emissions targets.",    "link": "", "published": datetime.now()},
        {"source": "BBC News",     "title": "Scientists discover potential cancer treatment",       "summary": "A breakthrough in oncology research.",              "link": "", "published": datetime.now()},
        {"source": "Reuters",      "title": "Oil prices fall amid supply concerns",                 "summary": "Crude oil prices dropped significantly.",           "link": "", "published": datetime.now()},
        {"source": "TechCrunch",   "title": "Startup raises $200M in Series C funding round",      "summary": "The fintech startup secured major investment.",     "link": "", "published": datetime.now()},
        {"source": "Al Jazeera",   "title": "Humanitarian crisis deepens in affected areas",       "summary": "Aid organizations call for urgent support.",        "link": "", "published": datetime.now()},
        {"source": "The Guardian", "title": "Renewable energy surpasses fossil fuels for first time", "summary": "A milestone in clean energy transition.",       "link": "", "published": datetime.now()},
    ]
    return pd.DataFrame(articles)