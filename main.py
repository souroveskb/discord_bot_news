#!/usr/bin/env python3
"""
News Summarizer — fetch, cluster, and summarize multi-source news
for publicly traded companies.

Usage:
    # Summarize all companies in the watchlist
    python main.py

    # Summarize specific tickers
    python main.py AAPL TSLA

    # Use a specific LLM provider
    python main.py --provider openai AAPL

    # Skip LLM summarization (just show clusters)
    python main.py --no-llm AAPL

    # Enrich articles with full text (slower but better summaries)
    python main.py --enrich AAPL
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime

import config
from news_fetcher import fetch_news_for_ticker, enrich_articles
from article_processor import cluster_articles, get_multi_source_clusters
from summarizer import (
    summarize_all_clusters,
    format_summaries_report,
    Summary,
)
from llm_provider import get_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")


def run(
    tickers: list[str] | None = None,
    provider_name: str | None = None,
    use_llm: bool = True,
    enrich: bool = False,
) -> dict[str, list[Summary]]:
    """
    Main pipeline: fetch → cluster → summarize.

    Args:
        tickers: List of tickers to process. Defaults to config.WATCHLIST.
        provider_name: LLM provider override ("claude", "openai", "gemini").
        use_llm: If False, skip LLM summarization and just show clusters.
        enrich: If True, attempt to extract full article text (slower).

    Returns:
        Dict mapping ticker -> list of Summary objects.
    """
    tickers = tickers or list(config.WATCHLIST.keys())
    provider = None
    if use_llm:
        try:
            provider = get_provider(provider_name)
            log.info(f"Using LLM provider: {provider.name()}")
        except Exception as e:
            log.warning(f"Could not initialize LLM provider: {e}")
            log.warning("Falling back to extractive summaries.")
            use_llm = False

    all_summaries: dict[str, list[Summary]] = {}

    for ticker in tickers:
        log.info(f"\n{'='*50}")
        log.info(f"Processing: {ticker}")
        log.info(f"{'='*50}")

        # ── Step 1: Fetch ─────────────────────────────────────────────────
        articles = fetch_news_for_ticker(ticker)
        if not articles:
            log.warning(f"No articles found for {ticker}")
            all_summaries[ticker] = []
            continue

        # ── Step 2: Enrich (optional) ─────────────────────────────────────
        if enrich:
            log.info("Enriching articles with full text...")
            articles = enrich_articles(articles)

        # ── Step 3: Cluster ───────────────────────────────────────────────
        clusters = cluster_articles(articles)
        multi_source = get_multi_source_clusters(clusters)

        log.info(
            f"Found {len(clusters)} story clusters, "
            f"{len(multi_source)} with multiple sources"
        )

        # if not multi_source:
        #     log.info(f"No multi-source stories for {ticker}.")
        #     # Show single-source clusters as a fallback
        #     if clusters:
        #         log.info("Top single-source stories:")
        #         for c in clusters[:3]:
        #             log.info(f"  - {c.representative_title[:80]}")
        #     all_summaries[ticker] = []
        #     continue
        if not multi_source:
            log.info(f"No multi-source stories for {ticker}. Falling back to top stories.")
            multi_source = clusters[:5]

        # ── Step 4: Summarize ─────────────────────────────────────────────
        if use_llm:
            summaries = summarize_all_clusters(multi_source, ticker, provider)
        else:
            # Just format clusters without LLM
            from summarizer import _fallback_summary, Summary as S

            summaries = []
            for c in multi_source:
                summaries.append(
                    S(
                        ticker=ticker,
                        headline=c.representative_title,
                        summary_text=_fallback_summary(c),
                        source_names=list(set(a.source for a in c.articles)),
                        source_urls=[a.url for a in c.articles if a.url],
                        article_count=len(c.articles),
                        cluster=c,
                    )
                )

        all_summaries[ticker] = summaries

    return all_summaries


def main():
    parser = argparse.ArgumentParser(
        description="Fetch and summarize multi-source news for public companies."
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        help="Ticker symbols to process (default: all in watchlist)",
    )
    parser.add_argument(
        "--provider",
        choices=["claude", "openai", "gemini"],
        default=None,
        help="LLM provider to use (default: config.LLM_PROVIDER)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM summarization, just show clusters",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Extract full article text (slower but better)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save report to output/ directory",
    )
    args = parser.parse_args()

    tickers = [t.upper() for t in args.tickers] if args.tickers else None

    summaries = run(
        tickers=tickers,
        provider_name=args.provider,
        use_llm=not args.no_llm,
        enrich=args.enrich,
    )

    # ── Output ────────────────────────────────────────────────────────────
    report = format_summaries_report(summaries)
    print(report)

    if args.save:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(config.OUTPUT_DIR, f"news_report_{ts}.txt")
        with open(path, "w") as f:
            f.write(report)
        log.info(f"Report saved to {path}")


if __name__ == "__main__":
    main()
