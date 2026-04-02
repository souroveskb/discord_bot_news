"""
News Fetcher — collects articles from multiple sources.

Priority order:
  1. NewsAPI  (structured, reliable, rate-limited on free tier)
  2. RSS feeds (free, no key needed)
  3. Web scraping via newspaper3k (fallback)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import config

log = logging.getLogger(__name__)


@dataclass
class Article:
    """Normalized article from any source."""

    title: str
    url: str
    source: str
    published: datetime | None = None
    snippet: str = ""        # short description / first paragraph
    full_text: str = ""      # full article body (if available)
    ticker: str = ""         # which company this was fetched for
    fetch_method: str = ""   # "newsapi" | "rss" | "scrape"

    # Populated later by the processor
    cluster_id: int | None = field(default=None, repr=False)

    def __hash__(self):
        return hash(self.url)

    def __eq__(self, other):
        return isinstance(other, Article) and self.url == other.url


# ── NewsAPI ───────────────────────────────────────────────────────────────────

def fetch_from_newsapi(query: str, ticker: str) -> list[Article]:
    """Fetch articles from NewsAPI.org (requires free API key)."""
    if not config.NEWSAPI_KEY:
        log.info("NewsAPI key not set — skipping.")
        return []

    try:
        from newsapi import NewsApiClient
    except ImportError:
        log.warning("newsapi-python not installed. pip install newsapi-python")
        return []

    api = NewsApiClient(api_key=config.NEWSAPI_KEY)
    from_date = (
        datetime.now(timezone.utc) - timedelta(days=config.NEWS_LOOKBACK_DAYS)
    ).strftime("%Y-%m-%d")

    try:
        resp = api.get_everything(
            q=query,
            from_param=from_date,
            language="en",
            sort_by="relevancy",
            page_size=config.MAX_ARTICLES_PER_SOURCE,
        )
    except Exception as e:
        log.error(f"NewsAPI error for '{query}': {e}")
        return []

    articles = []
    for item in resp.get("articles", []):
        pub = None
        if item.get("publishedAt"):
            try:
                pub = datetime.fromisoformat(
                    item["publishedAt"].replace("Z", "+00:00")
                )
            except ValueError:
                pass

        articles.append(
            Article(
                title=item.get("title", ""),
                url=item.get("url", ""),
                source=item.get("source", {}).get("name", "Unknown"),
                published=pub,
                snippet=item.get("description") or "",
                ticker=ticker,
                fetch_method="newsapi",
            )
        )
    log.info(f"NewsAPI: {len(articles)} articles for '{query}'")
    return articles


# ── RSS Feeds ─────────────────────────────────────────────────────────────────
def fetch_from_rss(query: str, ticker: str) -> list[Article]:
    """Scan configured RSS feeds for articles matching the query."""
    try:
        import feedparser
    except ImportError:
        log.warning("feedparser not installed. pip install feedparser")
        return []

    query_lower = query.lower()
    articles = []

    for feed_url in config.RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
        except Exception as e:
            log.warning(f"RSS parse error for {feed_url}: {e}")
            continue

        feed_name = feed.feed.get("title", feed_url)

        for entry in feed.entries[:50]:
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            text_blob = f"{title} {summary}".lower()

            # Require the full company name to appear
            if query_lower not in text_blob:
                continue

            pub = None
            if entry.get("published_parsed"):
                try:
                    parts = tuple(int(x) for x in entry.published_parsed[:6])
                    pub = datetime(*parts, tzinfo=timezone.utc)
                except Exception:
                    pass

            articles.append(
                Article(
                    title=title,
                    url=entry.get("link", ""),
                    source=feed_name,
                    published=pub,
                    snippet=summary[:500],
                    ticker=ticker,
                    fetch_method="rss",
                )
            )

            if len(articles) >= config.MAX_ARTICLES_PER_SOURCE:
                break

    log.info(f"RSS: {len(articles)} articles for '{query}'")
    return articles


# ── Web Scraping Fallback ─────────────────────────────────────────────────────

def _extract_article_text(url: str) -> str:
    """Use newspaper3k to extract full text from a URL."""
    try:
        from newspaper import Article as NArticle

        art = NArticle(url)
        art.download()
        art.parse()
        return art.text
    except Exception as e:
        log.debug(f"newspaper3k extraction failed for {url}: {e}")
        return ""


def fetch_via_scraping(query: str, ticker: str) -> list[Article]:
    """
    Google-free scraping: search via DuckDuckGo and extract articles.
    Used as a fallback when APIs return few results.
    """
    try:
        from ddgs import DDGS
    except ImportError:
        log.warning("duckduckgo-search not installed. pip install duckduckgo-search")
        return []

    articles = []
    try:
        with DDGS() as ddg:
            results = ddg.news(
                query,
                max_results=config.MAX_ARTICLES_PER_SOURCE,
                timelimit=f"{config.NEWS_LOOKBACK_DAYS}d",
            )
            for r in results:
                pub = None
                if r.get("date"):
                    try:
                        pub = datetime.fromisoformat(r["date"])
                    except (ValueError, TypeError):
                        pass

                articles.append(
                    Article(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        source=r.get("source", "Unknown"),
                        published=pub,
                        snippet=r.get("body", "")[:500],
                        ticker=ticker,
                        fetch_method="scrape",
                    )
                )
    except Exception as e:
        log.error(f"DuckDuckGo scraping error for '{query}': {e}")

    log.info(f"Scraping: {len(articles)} articles for '{query}'")
    return articles


# ── Enrich ────────────────────────────────────────────────────────────────────

def enrich_articles(articles: list[Article]) -> list[Article]:
    """Try to fill in full_text for articles that only have a snippet."""
    for art in articles:
        if not art.full_text and art.url:
            art.full_text = _extract_article_text(art.url)
    return articles


# ── Main Entry Point ──────────────────────────────────────────────────────────
def fetch_news_for_ticker(ticker: str) -> list[Article]:
    search_terms = config.WATCHLIST.get(ticker, [ticker])

    all_articles: dict[str, Article] = {}

    # Search each term individually for better relevance
    for term in search_terms:
        for art in fetch_from_newsapi(term, ticker):
            if art.url:
                all_articles[art.url] = art

        for art in fetch_from_rss(term, ticker):
            if art.url and art.url not in all_articles:
                all_articles[art.url] = art

    # Scraping — use the first term (most specific)
    for art in fetch_via_scraping(search_terms[0], ticker):
        if art.url and art.url not in all_articles:
            all_articles[art.url] = art

    articles = list(all_articles.values())
    log.info(f"Total unique articles for {ticker}: {len(articles)}")
    return articles


def fetch_all() -> dict[str, list[Article]]:
    """Fetch news for every ticker in the watchlist."""
    results = {}
    for ticker in config.WATCHLIST:
        results[ticker] = fetch_news_for_ticker(ticker)
    return results
