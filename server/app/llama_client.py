from __future__ import annotations

from typing import Any, AsyncGenerator, Dict, List, Optional
import httpx


class LlamaClient:
    """
    Minimal OpenAI-compatible client for llama.cpp server.
    Uses:
      - POST {base_url}/v1/chat/completions (stream/non-stream)
    """

    def __init__(self, base_url: str, model: str = "local", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 512) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()
        # OpenAI-style
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            # fallback
            return str(data)

    async def chat_stream(
        self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 512
    ) -> AsyncGenerator[str, None]:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    # llama.cpp streams as SSE: "data: {...}" lines
                    if line.startswith("data:"):
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            obj = httpx.Response(200, content=chunk).json()  # quick json parse hack
                        except Exception:
                            continue
                        # OpenAI delta
                        try:
                            delta = obj["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except Exception:
                            continue
