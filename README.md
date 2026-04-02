# News Summarizer Discord Bot

A Discord bot that fetches news about publicly traded companies from multiple sources, identifies stories covered by multiple outlets, and returns LLM-powered summaries as Discord embeds.

## Architecture

```
  Discord (/news AAPL)
        │
        ▼
    ┌────────┐
    │ bot.py │  ← Slash commands, embed formatting
    └───┬────┘
        │
        ▼
NewsAPI / RSS / DuckDuckGo
        │
        ▼
  ┌─────────────┐
  │ news_fetcher │  ← Fetch & deduplicate by URL
  └──────┬──────┘
         │
         ▼
┌──────────────────┐
│ article_processor │  ← TF-IDF clustering
└────────┬─────────┘
         │
         ▼
  ┌────────────┐      ┌──────────────┐
  │ summarizer │ ───► │ llm_provider │  ← Claude / OpenAI / Gemini
  └────────────┘      └──────────────┘
         │
         ▼
   Discord Embeds
```

## Quick Start

### 1. Discord Bot Setup

1. Go to [discord.com/developers/applications](https://discord.com/developers/applications)
2. Click **New Application** → name it → **Create**
3. Go to **Bot** tab:
   - Click **Reset Token** → copy and save it
   - Enable **Message Content Intent** under Privileged Gateway Intents
4. Go to **OAuth2 → URL Generator**:
   - Scopes: `bot`, `applications.commands`
   - Bot Permissions: `Send Messages`, `Embed Links`, `Use Slash Commands`
5. Copy the generated URL → open in browser → add bot to your server

### 2. Install & Run

```bash
# Clone / download the project, then:
cd news_summarizer

# Install dependencies with uv
uv sync

# Set environment variables
export DISCORD_BOT_TOKEN="your-discord-bot-token"
export ANTHROPIC_API_KEY="sk-ant-..."     # or OPENAI_API_KEY / GOOGLE_API_KEY
export NEWSAPI_KEY="..."                   # optional, from newsapi.org

# Run the bot
uv run bot.py
```

### 3. Use in Discord

```
/news AAPL                        # Fetch & summarize Apple news
/news TSLA enrich:True            # With full article extraction (slower)
/news MSFT provider:OpenAI        # Use a specific LLM
/watchlist                        # See current tickers
/addticker NVDA "NVIDIA, Nvidia Corp"  # Add a new ticker
```

## Configuration

Edit `config.py` to customize:

| Setting | What it does |
|---------|-------------|
| `LLM_PROVIDER` | Default LLM: `"claude"`, `"openai"`, or `"gemini"` |
| `WATCHLIST` | Ticker → search terms mapping |
| `NEWS_LOOKBACK_DAYS` | How far back to search (default: 3) |
| `SIMILARITY_THRESHOLD` | Clustering sensitivity (lower = more grouping) |
| `MIN_SOURCES_FOR_SUMMARY` | Sources needed to qualify as "multi-source" |
| `RSS_FEEDS` | RSS feed URLs to scan |

## Environment Variables

| Variable | Required | Source |
|----------|----------|--------|
| `DISCORD_BOT_TOKEN` | **Yes** | Discord Developer Portal |
| `ANTHROPIC_API_KEY` | If using Claude | [console.anthropic.com](https://console.anthropic.com) |
| `OPENAI_API_KEY` | If using OpenAI | [platform.openai.com](https://platform.openai.com) |
| `GOOGLE_API_KEY` | If using Gemini | [aistudio.google.com](https://aistudio.google.com) |
| `NEWSAPI_KEY` | Optional | [newsapi.org](https://newsapi.org) |
| `LLM_PROVIDER` | Optional | Overrides config default |

## uv Cheat Sheet

```bash
uv sync                    # Install all dependencies
uv add some-package        # Add a new dependency
uv run bot.py              # Run with the managed environment
uv run main.py AAPL        # CLI mode still works too
```

## Files

| File | Purpose |
|------|---------|
| `bot.py` | Discord bot — slash commands, embeds, async pipeline |
| `main.py` | CLI entry point (still works independently) |
| `config.py` | All settings, API keys, watchlist |
| `llm_provider.py` | Swappable LLM layer (Claude/OpenAI/Gemini) |
| `news_fetcher.py` | NewsAPI + RSS + DuckDuckGo scraping |
| `article_processor.py` | TF-IDF article clustering |
| `summarizer.py` | LLM summarization + report formatting |
| `pyproject.toml` | uv / pip project config |

## Extending

**Add an LLM provider**: Subclass `LLMProvider` in `llm_provider.py`, register in `_PROVIDERS`.

**Add a news source**: Add a `fetch_from_*()` function in `news_fetcher.py`, call it in `fetch_news_for_ticker()`.

**Add a slash command**: Add a `@tree.command()` function in `bot.py`.
