#!/usr/bin/env python3
"""
Discord bot for the News Summarizer.

Usage:
    uv run bot.py

Slash commands:
    /news <ticker>          — Fetch & summarize multi-source news
    /news <ticker> enrich   — Same but with full article extraction (slower)
    /watchlist              — Show current watchlist
    /addticker <ticker> <search_terms> — Add a ticker to the watchlist
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone

import discord
from discord import app_commands

import config
from news_fetcher import fetch_news_for_ticker, enrich_articles
from article_processor import cluster_articles, get_multi_source_clusters
from summarizer import summarize_cluster, Summary
from llm_provider import get_provider, LLMProvider

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bot")

# ── Bot Setup ─────────────────────────────────────────────────────────────────
intents = discord.Intents.default()
intents.message_content = True  # needed if you add prefix commands later

bot = discord.Client(intents=intents)
tree = app_commands.CommandTree(bot)

# Runtime watchlist (starts from config, can be extended via /addticker)
runtime_watchlist: dict[str, list[str]] = dict(config.WATCHLIST)


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_summary_embeds(
    ticker: str, summaries: list[Summary]
) -> list[discord.Embed]:
    """Convert summaries into Discord embeds (respecting the 4096 char limit)."""
    embeds = []

    if not summaries:
        embed = discord.Embed(
            title=f"📰 {ticker} — No Multi-Source Stories",
            description="No stories covered by 2+ sources were found in the lookback window.",
            color=discord.Color.greyple(),
            timestamp=datetime.now(timezone.utc),
        )
        return [embed]

    for i, s in enumerate(summaries, 1):
        # Truncate summary to fit embed description limit
        text = s.summary_text
        if len(text) > 2000:
            text = text[:2000] + "\n\n*…summary truncated*"
            
        
        embed = discord.Embed(
            title=f"📰 {ticker} — Story {i}/{len(summaries)}",
            description=text,
            color=discord.Color.blue(),
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(
            name="Headline",
            value=s.headline[:256],
            inline=False,
        )
        embed.add_field(
            name="Sources",
            value=", ".join(s.source_names) or "Unknown",
            inline=True,
        )
        embed.add_field(
            name="Articles",
            value=str(s.article_count),
            inline=True,
        )

        # Add up to 3 source links
        links = [f"[{s.source_names[j] if j < len(s.source_names) else 'Link'}]({url})"
                 for j, url in enumerate(s.source_urls[:3])]
        if links:
            embed.add_field(
                name="Read More",
                value=" · ".join(links),
                inline=False,
            )

        embed.set_footer(text=f"Provider: {config.LLM_PROVIDER} | Lookback: {config.NEWS_LOOKBACK_DAYS}d")
        embeds.append(embed)

    return embeds


async def run_pipeline(
    ticker: str,
    enrich: bool = False,
    provider: LLMProvider | None = None,
) -> list[Summary]:
    """Run the full fetch → cluster → summarize pipeline in a thread."""

    def _blocking():
        # Fetch
        articles = fetch_news_for_ticker(ticker)
        if not articles:
            return []

        # Enrich (optional)
        if enrich:
            enrich_articles(articles)

        # Cluster
        clusters = cluster_articles(articles)
        multi = get_multi_source_clusters(clusters)

        # Fall back to top single-source stories if no multi-source found
        to_summarize = multi if multi else clusters[:5]

        p = provider or get_provider()
        summaries = []
        for cluster in to_summarize:
            summaries.append(summarize_cluster(cluster, ticker, p))
        return summaries

    # Run blocking IO in a thread so we don't block the event loop
    return await asyncio.to_thread(_blocking)


# ── Slash Commands ────────────────────────────────────────────────────────────

@tree.command(name="news", description="Fetch and summarize multi-source news for a stock ticker")
@app_commands.describe(
    ticker="Stock ticker symbol (e.g. AAPL, TSLA, MSFT)",
    enrich="Extract full article text for better summaries (slower)",
    provider="LLM provider override",
)
@app_commands.choices(
    provider=[
        app_commands.Choice(name="Claude", value="claude"),
        app_commands.Choice(name="OpenAI", value="openai"),
        app_commands.Choice(name="Gemini", value="gemini"),
    ]
)
async def news_command(
    interaction: discord.Interaction,
    ticker: str,
    enrich: bool = False,
    provider: app_commands.Choice[str] | None = None,
):
    ticker = ticker.upper().strip()

    # If the ticker isn't in the watchlist, use it as its own search term
    if ticker not in runtime_watchlist:
        runtime_watchlist[ticker] = [ticker]
        # Temporarily patch config so the fetcher sees it
        config.WATCHLIST[ticker] = [ticker]

    await interaction.response.defer(thinking=True)

    try:
        llm = get_provider(provider.value if provider else None)
        summaries = await run_pipeline(ticker, enrich=enrich, provider=llm)
        embeds = build_summary_embeds(ticker, summaries)

        # Discord allows max 10 embeds per message
        # for batch_start in range(0, len(embeds), 10):
        #     batch = embeds[batch_start : batch_start + 10]
        #     if batch_start == 0:
        #         await interaction.followup.send(embeds=batch)
        #     else:
        #         await interaction.followup.send(embeds=batch)
        for i, embed in enumerate(embeds):
            await interaction.followup.send(embed=embed)

    except Exception as e:
        log.exception(f"Pipeline error for {ticker}")
        await interaction.followup.send(
            embed=discord.Embed(
                title="❌ Error",
                description=f"Failed to process **{ticker}**:\n```{str(e)[:500]}```",
                color=discord.Color.red(),
            )
        )


@tree.command(name="watchlist", description="Show the current company watchlist")
async def watchlist_command(interaction: discord.Interaction):
    lines = []
    for ticker, terms in runtime_watchlist.items():
        lines.append(f"**{ticker}** → {', '.join(terms)}")

    embed = discord.Embed(
        title="📋 Watchlist",
        description="\n".join(lines) if lines else "Watchlist is empty.",
        color=discord.Color.green(),
    )
    embed.set_footer(text=f"Use /addticker to add more | /news <ticker> to fetch")
    await interaction.response.send_message(embed=embed)


@tree.command(name="addticker", description="Add a ticker to the watchlist")
@app_commands.describe(
    ticker="Stock ticker symbol (e.g. NVDA)",
    search_terms='Comma-separated search terms (e.g. "NVIDIA, Nvidia Corp")',
)
async def addticker_command(
    interaction: discord.Interaction,
    ticker: str,
    search_terms: str,
):
    ticker = ticker.upper().strip()
    terms = [t.strip() for t in search_terms.split(",") if t.strip()]
    if not terms:
        terms = [ticker]

    runtime_watchlist[ticker] = terms
    config.WATCHLIST[ticker] = terms

    await interaction.response.send_message(
        embed=discord.Embed(
            title="✅ Ticker Added",
            description=f"**{ticker}** → {', '.join(terms)}",
            color=discord.Color.green(),
        )
    )


# ── Bot Events ────────────────────────────────────────────────────────────────

@bot.event
async def on_ready():
    await tree.sync()
    if bot.user:
        log.info(f"Bot is ready: {bot.user} (ID: {bot.user.id})")
    log.info(f"LLM provider: {config.LLM_PROVIDER}")
    log.info(f"Watchlist: {list(runtime_watchlist.keys())}")
    log.info("Slash commands synced.")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    token = os.getenv("DISCORD_BOT_TOKEN", "")
    if not token:
        print("ERROR: Set DISCORD_BOT_TOKEN environment variable.")
        print("  export DISCORD_BOT_TOKEN='your-token-here'")
        raise SystemExit(1)

    bot.run(token)


if __name__ == "__main__":
    main()
