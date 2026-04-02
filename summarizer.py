"""
Summarizer — sends clustered articles to the LLM for multi-source summarization.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from llm_provider import LLMProvider, get_provider
from article_processor import StoryCluster, format_cluster_for_prompt

log = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a financial news analyst. Your job is to produce
concise, factual summaries of news stories that have been covered by multiple
sources. For each story:

1. State the core facts that ALL sources agree on.
2. Note any significant discrepancies between sources.
3. Highlight market-relevant implications (earnings, regulation, partnerships, etc.)
4. Keep each summary to 200 to 250 words.
5. End with a "Sources" list of the outlets that covered the story.

Be precise with numbers, dates, and names. Do not speculate beyond what the
articles state. Write in a professional, neutral tone."""


@dataclass
class Summary:
    """A summarized news story."""

    ticker: str
    headline: str
    summary_text: str
    source_names: list[str]
    source_urls: list[str]
    article_count: int
    cluster: StoryCluster


def summarize_cluster(
    cluster: StoryCluster,
    ticker: str,
    provider: LLMProvider | None = None,
) -> Summary:
    """
    Summarize a single story cluster using the configured LLM.
    """
    if provider is None:
        provider = get_provider()

    formatted = format_cluster_for_prompt(cluster)

    prompt = f"""Summarize the following news story about {ticker}, which has
been covered by {cluster.source_count} different sources. Synthesize the
information into a single coherent summary.

{formatted}

Provide your summary now:"""

    log.info(
        f"Summarizing cluster '{cluster.representative_title[:50]}...' "
        f"({cluster.source_count} sources) via {provider.name()}"
    )

    try:
        text = provider.summarize(prompt, system=SYSTEM_PROMPT)
    except Exception as e:
        log.error(f"LLM summarization failed: {e}")
        text = _fallback_summary(cluster)

    return Summary(
        ticker=ticker,
        headline=cluster.representative_title,
        summary_text=text,
        source_names=list(set(a.source for a in cluster.articles)),
        source_urls=[a.url for a in cluster.articles if a.url],
        article_count=len(cluster.articles),
        cluster=cluster,
    )


def summarize_all_clusters(
    clusters: list[StoryCluster],
    ticker: str,
    provider: LLMProvider | None = None,
) -> list[Summary]:
    """Summarize all clusters for a ticker."""
    if provider is None:
        provider = get_provider()

    summaries = []
    for cluster in clusters:
        summaries.append(summarize_cluster(cluster, ticker, provider))
    return summaries


def _fallback_summary(cluster: StoryCluster) -> str:
    """Simple extractive fallback if the LLM is unavailable."""
    parts = [f"**{cluster.representative_title}**\n"]
    parts.append(
        f"This story was covered by {cluster.source_count} sources: "
        f"{', '.join(set(a.source for a in cluster.articles))}.\n"
    )
    # Use the longest snippet as the summary
    best = max(cluster.articles, key=lambda a: len(a.snippet or a.full_text or ""))
    text = best.full_text or best.snippet
    if text:
        parts.append(text[:800])
    return "\n".join(parts)


def format_summaries_report(
    summaries_by_ticker: dict[str, list[Summary]],
) -> str:
    """Format all summaries into a readable text report."""
    lines = []
    lines.append("=" * 70)
    lines.append("  MULTI-SOURCE NEWS SUMMARY REPORT")
    lines.append("=" * 70)

    for ticker, summaries in summaries_by_ticker.items():
        lines.append(f"\n{'─' * 70}")
        lines.append(f"  {ticker}")
        lines.append(f"{'─' * 70}")

        if not summaries:
            lines.append("  No multi-source stories found.\n")
            continue

        for i, s in enumerate(summaries, 1):
            lines.append(f"\n  [{i}] {s.headline}")
            lines.append(f"      Sources ({s.article_count}): {', '.join(s.source_names)}")
            lines.append(f"      {'~' * 50}")
            # Indent summary text
            for para in s.summary_text.split("\n"):
                lines.append(f"      {para}")
            lines.append("")
            if s.source_urls:
                lines.append("      Links:")
                for url in s.source_urls[:5]:
                    lines.append(f"        - {url}")
            lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)
