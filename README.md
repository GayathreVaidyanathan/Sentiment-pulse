# 🧠 SentimentPulse — Live NLP News Sentiment Dashboard

> Fetch live news headlines from RSS feeds, analyze sentiment using HuggingFace Transformers, cluster topics with TF-IDF + KMeans, and monitor the mood of the news in real time.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=flat-square)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

| Feature | Description |
|---|---|
| 📡 **Live RSS Fetching** | Pulls latest headlines from BBC, Reuters, TechCrunch and more |
| 🤗 **HuggingFace Sentiment** | DistilBERT-based positive/negative/neutral classification |
| 🗂 **Topic Clustering** | TF-IDF + KMeans groups headlines into automatic topic clusters |
| 📊 **Sentiment Trends** | Time-series chart of sentiment scores across feeds |
| 🌍 **Source Breakdown** | Per-source sentiment comparison |
| 🔴 **Live Feed** | Scrolling headline feed with sentiment badges |

---

## 🗂 Project Structure
sentiment-dashboard/
├── app.py                    # Entry point
├── src/
│   ├── init.py
│   ├── feeds.py              # RSS feed fetching + parsing
│   ├── sentiment.py          # HuggingFace sentiment pipeline
│   └── clustering.py         # TF-IDF + KMeans topic clustering
├── assets/
│   └── style.css             # App styling
├── tests/
│   ├── init.py
│   └── test_sentiment.py     # Unit tests
├── .streamlit/
│   └── config.toml           # Streamlit theme + server config
├── requirements.txt
├── .gitignore
└── README.md


---

## 🚀 Getting Started

```bash
git clone https://github.com/GayathreVaidyanathan/sentiment-dashboard.git
cd sentiment-dashboard
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 🛠 Tech Stack

- **Streamlit** — App framework
- **HuggingFace Transformers** — DistilBERT sentiment analysis
- **feedparser** — RSS feed parsing
- **Scikit-learn** — TF-IDF vectorization + KMeans clustering
- **Plotly** — Interactive charts
- **Pandas + NumPy** — Data wrangling

---

## 📡 Supported News Sources

- BBC News
- Reuters
- TechCrunch
- Al Jazeera
- The Guardian

---

## 🙋 Author

Built by [Gayathre Vaidyanathan](https://github.com/GayathreVaidyanathan) · Final Year M.Sc. Data Science · Amrita Vishwa Vidyapeetham