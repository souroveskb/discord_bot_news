"""
Article Processor — deduplicates and clusters articles about the same story.

Uses TF-IDF + cosine similarity to group articles, so stories covered by
multiple outlets are identified and can be summarized together.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from collections import defaultdict

from news_fetcher import Article
import config

log = logging.getLogger(__name__)


@dataclass
class StoryCluster:
    """A group of articles covering the same story."""

    cluster_id: int
    articles: list[Article]
    sources: list[str]
    representative_title: str  # title of the most "central" article

    @property
    def source_count(self) -> int:
        return len(set(self.sources))

    @property
    def is_multi_source(self) -> bool:
        return self.source_count >= config.MIN_SOURCES_FOR_SUMMARY

    def __repr__(self) -> str:
        return (
            f"Cluster({self.cluster_id}, "
            f"sources={self.source_count}, "
            f"articles={len(self.articles)}, "
            f"title='{self.representative_title[:60]}...')"
        )


# ── Text Preprocessing ───────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Basic text cleaning for similarity computation."""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _get_article_text(article: Article) -> str:
    """Get the best available text for an article."""
    parts = [article.title or ""]
    if article.snippet:
        parts.append(article.snippet)
    if article.full_text:
        # Use first ~500 chars of full text to keep TF-IDF manageable
        parts.append(article.full_text[:500])
    return " ".join(parts)


# ── Clustering ────────────────────────────────────────────────────────────────

def cluster_articles(articles: list[Article]) -> list[StoryCluster]:
    """
    Cluster articles by content similarity using TF-IDF + cosine similarity.
    Falls back to title-only matching if sklearn is unavailable.
    """
    if len(articles) <= 1:
        if articles:
            return [_make_cluster(0, articles)]
        return []

    try:
        return _cluster_tfidf(articles)
    except ImportError:
        log.warning("scikit-learn not available — falling back to simple matching.")
        return _cluster_simple(articles)


def _cluster_tfidf(articles: list[Article]) -> list[StoryCluster]:
    """Cluster using TF-IDF vectors and agglomerative clustering."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    texts = [_clean_text(_get_article_text(a)) for a in articles]

    # Build TF-IDF matrix
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        min_df=1,
        max_df=0.95,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    sim_matrix = cosine_similarity(tfidf_matrix)

    # Greedy clustering: assign each article to the first cluster it's
    # similar enough to, or create a new cluster.
    n = len(articles)
    labels = [-1] * n
    current_cluster = 0

    for i in range(n):
        if labels[i] != -1:
            continue
        # Start a new cluster with article i
        labels[i] = current_cluster
        for j in range(i + 1, n):
            if labels[j] != -1:
                continue
            if sim_matrix[i, j] >= config.SIMILARITY_THRESHOLD:
                labels[j] = current_cluster
        current_cluster += 1

    # Build StoryCluster objects
    cluster_map: dict[int, list[Article]] = defaultdict(list)
    for idx, art in enumerate(articles):
        art.cluster_id = labels[idx]
        cluster_map[labels[idx]].append(art)

    clusters = []
    for cid, arts in sorted(cluster_map.items()):
        clusters.append(_make_cluster(cid, arts))

    clusters.sort(key=lambda c: c.source_count, reverse=True)
    return clusters


def _cluster_simple(articles: list[Article]) -> list[StoryCluster]:
    """
    Fallback: cluster by exact significant-word overlap in titles.
    Less accurate but requires no external libraries.
    """
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
        "to", "for", "of", "and", "or", "but", "not", "with", "by", "from",
        "its", "it", "this", "that", "has", "have", "had", "be", "been",
        "will", "would", "could", "should", "may", "can", "do", "does",
        "s", "t", "re", "ve", "ll", "d", "m",
    }

    def title_words(title: str) -> set[str]:
        words = set(_clean_text(title).split())
        return words - stop_words

    clusters: list[StoryCluster] = []
    assigned = [False] * len(articles)

    for i, art_i in enumerate(articles):
        if assigned[i]:
            continue
        group = [art_i]
        assigned[i] = True
        words_i = title_words(art_i.title)

        for j in range(i + 1, len(articles)):
            if assigned[j]:
                continue
            words_j = title_words(articles[j].title)
            if not words_i or not words_j:
                continue
            overlap = len(words_i & words_j) / min(len(words_i), len(words_j))
            if overlap >= 0.5:
                group.append(articles[j])
                assigned[j] = True

        clusters.append(_make_cluster(len(clusters), group))

    clusters.sort(key=lambda c: c.source_count, reverse=True)
    return clusters


def _make_cluster(cluster_id: int, articles: list[Article]) -> StoryCluster:
    """Build a StoryCluster, picking the longest title as representative."""
    sources = [a.source for a in articles]
    # Pick the article with the longest title as representative
    rep = max(articles, key=lambda a: len(a.title))
    return StoryCluster(
        cluster_id=cluster_id,
        articles=articles,
        sources=sources,
        representative_title=rep.title,
    )


# ── Public Helpers ────────────────────────────────────────────────────────────

def get_multi_source_clusters(
    clusters: list[StoryCluster],
) -> list[StoryCluster]:
    """Return only clusters covered by multiple distinct sources."""
    return [c for c in clusters if c.is_multi_source]


def format_cluster_for_prompt(cluster: StoryCluster) -> str:
    """Format a cluster's articles into text suitable for an LLM prompt."""
    parts = [f"STORY: {cluster.representative_title}\n"]
    parts.append(f"Covered by {cluster.source_count} sources:\n")

    for i, art in enumerate(cluster.articles, 1):
        parts.append(f"\n--- Source {i}: {art.source} ---")
        parts.append(f"Title: {art.title}")
        parts.append(f"URL: {art.url}")
        if art.published:
            parts.append(f"Published: {art.published.strftime('%Y-%m-%d %H:%M UTC')}")
        text = art.full_text or art.snippet
        if text:
            # Limit per-article text to keep prompt manageable
            parts.append(f"Content:\n{text[:1500]}")
        parts.append("")

    return "\n".join(parts)
