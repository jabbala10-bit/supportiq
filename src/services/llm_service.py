"""
src/services/llm_service.py
----------------------------
Ollama LLM adapter — wraps the Ollama REST API for text generation.

Design: Single service class that provides both a raw async chat()
interface (for direct agent use) and a LangChain-compatible instance
(for the SQL ReAct agent via create_react_agent).

See ADR-001: Why Ollama over vLLM for the support use case.
"""

from __future__ import annotations

import httpx
from langchain_ollama import ChatOllama

from src.observability.logging import get_logger

logger = get_logger(__name__)


class LLMService:
    """Async adapter for Ollama-hosted LLMs."""

    def __init__(
        self,
        ollama_base_url: str,
        model_name: str = "qwen2.5:7b",
        timeout_seconds: float = 120.0,
    ) -> None:
        self._base_url = ollama_base_url.rstrip("/")
        self._model    = model_name
        self._timeout  = timeout_seconds
        self._client   = httpx.AsyncClient(timeout=timeout_seconds)

    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> str:
        """Single-turn chat completion via Ollama /api/chat.

        Args:
            system_prompt: System-level instructions for the model.
            user_message:  The user/agent message.
            temperature:   0.0 = deterministic, higher = more creative.
            max_tokens:    Maximum tokens to generate.

        Returns:
            The model's text response.
        """
        payload = {
            "model":  self._model,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": 42,               # Reproducible for audit purposes
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
        }

        try:
            resp = await self._client.post(f"{self._base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except httpx.HTTPStatusError as exc:
            logger.error("llm_service.http_error", status=exc.response.status_code)
            raise
        except httpx.TimeoutException:
            logger.error("llm_service.timeout", model=self._model)
            raise

    def as_langchain_llm(self) -> ChatOllama:
        """Return a LangChain ChatOllama for use with create_react_agent().

        The SQL agent uses this to get tool-calling capability from LangGraph's
        prebuilt ReAct agent. Other agents use the raw chat() method directly
        since they control their own prompting.
        """
        return ChatOllama(
            model=self._model,
            base_url=self._base_url,
            temperature=0.1,
        )

    async def health_check(self) -> bool:
        """Verify Ollama is reachable and the model is loaded."""
        try:
            resp = await self._client.get(f"{self._base_url}/api/tags")
            models = [m["name"] for m in resp.json().get("models", [])]
            return self._model in models
        except Exception:
            return False

    async def close(self) -> None:
        """Close HTTP client. Called at app shutdown."""
        await self._client.aclose()
