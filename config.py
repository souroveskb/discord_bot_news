import os
from dotenv import load_dotenv
load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
# News
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

# LLM providers (only the one you use needs to be set)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")  # Gemini

# ── LLM Settings ─────────────────────────────────────────────────────────────
# Switch provider by changing this: "claude" | "openai" | "gemini"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "claude")

LLM_MODELS = {
    "claude": "claude-sonnet-4-20250514",
    "openai": "gpt-4o",
    "gemini": "gemini-2.0-flash",
}

# ── Company Watchlist ─────────────────────────────────────────────────────────
# Map of ticker -> search terms used for news queries
WATCHLIST = {
    "AAPL": ["Apple", "Apple Inc"],
    "MSFT": ["Microsoft", "Microsoft Corp"],
    "GOOGL": ["Google", "Alphabet"],
    "AMZN": ["Amazon", "Amazon.com"],
    "TSLA": ["Tesla", "Tesla Inc"],
}

# ── Fetcher Settings ─────────────────────────────────────────────────────────
# How many days back to look for news
NEWS_LOOKBACK_DAYS = 1

# Max articles to fetch per company per source
MAX_ARTICLES_PER_SOURCE = 10

# RSS feeds to check (financial/tech news)
RSS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline",
    "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://feeds.reuters.com/reuters/businessNews",
    "https://techcrunch.com/feed/",
]

# ── Similarity Settings ──────────────────────────────────────────────────────
# Threshold for considering two articles as covering the "same story"
SIMILARITY_THRESHOLD = 0.25

# Minimum number of sources covering a story to include it in the summary
MIN_SOURCES_FOR_SUMMARY = 2

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
