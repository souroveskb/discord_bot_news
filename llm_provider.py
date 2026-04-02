"""
LLM Provider Abstraction Layer.
Swap between Claude, OpenAI, and Gemini by changing LLM_PROVIDER in config.py.
"""

from abc import ABC, abstractmethod
import config


class LLMProvider(ABC):
    """Base class for all LLM providers."""

    @abstractmethod
    def summarize(self, prompt: str, system: str = "") -> str:
        """Send a prompt and return the text response."""
        ...

    @abstractmethod
    def name(self) -> str:
        ...


class ClaudeProvider(LLMProvider):
    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self.model = config.LLM_MODELS["claude"]

    def name(self) -> str:
        return f"Claude ({self.model})"

    def summarize(self, prompt: str, system: str = "") -> str:
        kwargs = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        response = self.client.messages.create(**kwargs)
        return response.content[0].text


class OpenAIProvider(LLMProvider):
    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.LLM_MODELS["openai"]

    def name(self) -> str:
        return f"OpenAI ({self.model})"

    def summarize(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096,
        )
        return response.choices[0].message.content


class GeminiProvider(LLMProvider):
    def __init__(self):
        import google.generativeai as genai

        genai.configure(api_key=config.GOOGLE_API_KEY)
        self.model_name = config.LLM_MODELS["gemini"]
        self.model = genai.GenerativeModel(
            self.model_name,
            system_instruction=None,
        )

    def name(self) -> str:
        return f"Gemini ({self.model_name})"

    def summarize(self, prompt: str, system: str = "") -> str:
        import google.generativeai as genai

        # Gemini handles system instructions via model config
        if system:
            model = genai.GenerativeModel(
                self.model_name, system_instruction=system
            )
        else:
            model = self.model
        response = model.generate_content(prompt)
        return response.text


# ── Factory ───────────────────────────────────────────────────────────────────

_PROVIDERS = {
    "claude": ClaudeProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
}


def get_provider(provider_name: str | None = None) -> LLMProvider:
    """
    Return an LLM provider instance.

    Args:
        provider_name: "claude", "openai", or "gemini".
                       Defaults to config.LLM_PROVIDER.
    """
    name = (provider_name or config.LLM_PROVIDER).lower()
    if name not in _PROVIDERS:
        raise ValueError(
            f"Unknown provider '{name}'. Choose from: {list(_PROVIDERS.keys())}"
        )
    return _PROVIDERS[name]()
