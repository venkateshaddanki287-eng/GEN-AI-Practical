"""
llm_client.py — one interface over hosted LLM APIs (Anthropic, Gemini) and a local Ollama model.

    from llm_client import create_client, Message

    llm = create_client("ollama:llama3.2")                 # local
    llm = create_client("anthropic:claude-sonnet-5-5")     # hosted (needs ANTHROPIC_API_KEY)
    llm = create_client("gemini:gemini-2.5-flash-lite")    # hosted (needs GEMINI_API_KEY)

    resp = llm.chat([Message.user("Say hi")], system="Be brief.", max_tokens=100)
    print(resp.text, resp.usage)

    for chunk in llm.stream([Message.user("Count to 5")]):
        print(chunk, end="", flush=True)

Calling code depends only on the `LLMClient` protocol, so swapping providers is a
one-string change. Standard library only (no requests/httpx/SDKs).
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Protocol, Sequence, runtime_checkable

__all__ = [
    "Message", "Usage", "ChatResponse", "LLMError", "LLMClient",
    "AnthropicClient", "GeminiClient", "OllamaClient", "FallbackClient", "create_client",
]

Role = Literal["system", "user", "assistant"]
FinishReason = Literal["stop", "length", "other"]


# --------------------------------------------------------------------------- #
# Common types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Message:
    role: Role
    content: str

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls("system", content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls("user", content)

    @classmethod
    def assistant(cls, content: str) -> "Message":
        return cls("assistant", content)


@dataclass
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class ChatResponse:
    text: str
    model: str
    provider: str
    finish_reason: FinishReason
    usage: Usage = field(default_factory=Usage)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class LLMError(Exception):
    """Every provider failure surfaces as this one exception type."""

    def __init__(self, message: str, *, provider: str, status: int | None = None,
                 retryable: bool = False):
        super().__init__(message)
        self.provider = provider
        self.status = status
        self.retryable = retryable


@runtime_checkable
class LLMClient(Protocol):
    provider: str
    model: str

    def chat(self, messages: Sequence[Message], *, system: str | None = None,
             max_tokens: int = 1024, temperature: float | None = None,
             stop: Sequence[str] | None = None) -> ChatResponse: ...

    def stream(self, messages: Sequence[Message], *, system: str | None = None,
               max_tokens: int = 1024, temperature: float | None = None,
               stop: Sequence[str] | None = None) -> Iterator[str]: ...


# --------------------------------------------------------------------------- #
# Shared HTTP plumbing
# --------------------------------------------------------------------------- #
class _HTTPClient:
    provider = "base"

    def __init__(self, model: str, base_url: str, *, timeout: float = 120.0,
                 max_retries: int = 2):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def _headers(self) -> dict[str, str]:
        return {"content-type": "application/json"}

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(0.5 * 2 ** attempt, 8.0) + random.uniform(0, 0.25)

    def _post(self, path: str, body: dict[str, Any]):
        """POST JSON, retrying 408/409/429/5xx and connection errors. Returns the open response."""
        url = self.base_url + path
        data = json.dumps(body).encode()
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")
                retryable = e.code in (408, 409, 429) or e.code >= 500
                if retryable and attempt < self.max_retries:
                    time.sleep(self._backoff(attempt, e.headers.get("retry-after")))
                    continue
                raise LLMError(f"{self.provider} HTTP {e.code}: {detail[:500]}",
                               provider=self.provider, status=e.code,
                               retryable=retryable) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.max_retries:
                    time.sleep(self._backoff(attempt, None))
                    continue
                reason = getattr(e, "reason", e)
                raise LLMError(f"{self.provider}: cannot reach {url} ({reason})",
                               provider=self.provider, retryable=True) from e
        raise AssertionError("unreachable")

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._post(path, body) as resp:
            return json.loads(resp.read())

    @staticmethod
    def _split_system(messages: Sequence[Message], system: str | None
                      ) -> tuple[str | None, list[Message]]:
        """Merge the `system=` kwarg and any system-role messages into one string."""
        parts = [system] if system else []
        rest = []
        for m in messages:
            (parts.append(m.content) if m.role == "system" else rest.append(m))
        return ("\n\n".join(parts) or None), rest


# --------------------------------------------------------------------------- #
# Hosted: Anthropic Messages API
# --------------------------------------------------------------------------- #
class AnthropicClient(_HTTPClient):
    provider = "anthropic"
    _FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}

    def __init__(self, model: str = "claude-sonnet-5-5", *, api_key: str | None = None,
                 base_url: str = "https://api.anthropic.com", api_version: str = "2023-06-01",
                 **kw):
        super().__init__(model, base_url, **kw)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set", provider=self.provider)
        self.api_version = api_version

    def _headers(self) -> dict[str, str]:
        return {"content-type": "application/json", "x-api-key": self.api_key,
                "anthropic-version": self.api_version}

    def _body(self, messages, system, max_tokens, temperature, stop, stream):
        sys_text, msgs = self._split_system(messages, system)
        body: dict[str, Any] = {
            "model": self.model, "max_tokens": max_tokens, "stream": stream,
            "messages": [{"role": m.role, "content": m.content} for m in msgs],
        }
        if sys_text:
            body["system"] = sys_text
        if temperature is not None:
            body["temperature"] = temperature
        if stop:
            body["stop_sequences"] = list(stop)
        return body

    def chat(self, messages, *, system=None, max_tokens=1024, temperature=None, stop=None):
        raw = self._post_json("/v1/messages",
                              self._body(messages, system, max_tokens, temperature, stop, False))
        text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
        u = raw.get("usage", {})
        return ChatResponse(
            text=text, model=raw.get("model", self.model), provider=self.provider,
            finish_reason=self._FINISH.get(raw.get("stop_reason"), "other"),
            usage=Usage(u.get("input_tokens"), u.get("output_tokens")), raw=raw)

    def stream(self, messages, *, system=None, max_tokens=1024, temperature=None, stop=None):
        body = self._body(messages, system, max_tokens, temperature, stop, True)
        with self._post("/v1/messages", body) as resp:
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                etype = event.get("type")
                if etype == "content_block_delta" and event["delta"].get("type") == "text_delta":
                    yield event["delta"]["text"]
                elif etype == "error":
                    err = event.get("error", {})
                    raise LLMError(f"anthropic stream error: {err.get('message', err)}",
                                   provider=self.provider,
                                   retryable=err.get("type") == "overloaded_error")
                elif etype == "message_stop":
                    return


# --------------------------------------------------------------------------- #
# Local: Ollama
# --------------------------------------------------------------------------- #
class OllamaClient(_HTTPClient):
    provider = "ollama"

    def __init__(self, model: str = "llama3.2", *, base_url: str | None = None,
                 keep_alive: str | None = None, **kw):
        kw.setdefault("max_retries", 1)  # a local server is either up or it isn't
        super().__init__(model, base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434"), **kw)
        self.keep_alive = keep_alive

    def _body(self, messages, system, max_tokens, temperature, stop, stream):
        sys_text, msgs = self._split_system(messages, system)
        wire = ([{"role": "system", "content": sys_text}] if sys_text else []) + \
               [{"role": m.role, "content": m.content} for m in msgs]
        options: dict[str, Any] = {"num_predict": max_tokens}
        if temperature is not None:
            options["temperature"] = temperature
        if stop:
            options["stop"] = list(stop)
        body: dict[str, Any] = {"model": self.model, "messages": wire,
                                "stream": stream, "options": options}
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        return body

    @staticmethod
    def _finish(raw: dict[str, Any]) -> FinishReason:
        return {"stop": "stop", "length": "length"}.get(raw.get("done_reason", "stop"), "other")

    def _check(self, raw: dict[str, Any]) -> None:
        if "error" in raw:
            raise LLMError(f"ollama: {raw['error']}", provider=self.provider)

    def chat(self, messages, *, system=None, max_tokens=1024, temperature=None, stop=None):
        raw = self._post_json("/api/chat",
                              self._body(messages, system, max_tokens, temperature, stop, False))
        self._check(raw)
        return ChatResponse(
            text=raw.get("message", {}).get("content", ""), model=raw.get("model", self.model),
            provider=self.provider, finish_reason=self._finish(raw),
            usage=Usage(raw.get("prompt_eval_count"), raw.get("eval_count")), raw=raw)

    def stream(self, messages, *, system=None, max_tokens=1024, temperature=None, stop=None):
        body = self._body(messages, system, max_tokens, temperature, stop, True)
        with self._post("/api/chat", body) as resp:
            for line in resp:  # NDJSON: one object per line
                if not line.strip():
                    continue
                chunk = json.loads(line)
                self._check(chunk)
                text = chunk.get("message", {}).get("content", "")
                if text:
                    yield text
                if chunk.get("done"):
                    return


# --------------------------------------------------------------------------- #
# Hosted: Google Gemini API
# --------------------------------------------------------------------------- #
class GeminiClient(_HTTPClient):
    provider = "gemini"
    _FINISH = {"STOP": "stop", "MAX_TOKENS": "length"}

    def __init__(self, model: str = "gemini-2.5-flash-lite", *, api_key: str | None = None,
                 base_url: str = "https://generativelanguage.googleapis.com", **kw):
        super().__init__(model, base_url, **kw)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set", provider=self.provider)

    def _headers(self) -> dict[str, str]:
        return {"content-type": "application/json", "x-goog-api-key": self.api_key}

    def _body(self, messages, system, max_tokens, temperature, stop):
        sys_text, msgs = self._split_system(messages, system)
        config: dict[str, Any] = {"maxOutputTokens": max_tokens}
        if temperature is not None:
            config["temperature"] = temperature
        if stop:
            config["stopSequences"] = list(stop)
        body: dict[str, Any] = {
            "contents": [{"role": "model" if m.role == "assistant" else "user",
                          "parts": [{"text": m.content}]} for m in msgs],
            "generationConfig": config,
        }
        if sys_text:
            body["systemInstruction"] = {"parts": [{"text": sys_text}]}
        return body

    @staticmethod
    def _text(raw: dict[str, Any]) -> str:
        cands = raw.get("candidates") or [{}]
        return "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))

    def chat(self, messages, *, system=None, max_tokens=1024, temperature=None, stop=None):
        raw = self._post_json(f"/v1beta/models/{self.model}:generateContent",
                              self._body(messages, system, max_tokens, temperature, stop))
        u = raw.get("usageMetadata", {})
        reason = (raw.get("candidates") or [{}])[0].get("finishReason")
        return ChatResponse(
            text=self._text(raw), model=raw.get("modelVersion", self.model), provider=self.provider,
            finish_reason=self._FINISH.get(reason, "other"),
            usage=Usage(u.get("promptTokenCount"), u.get("candidatesTokenCount")), raw=raw)

    def stream(self, messages, *, system=None, max_tokens=1024, temperature=None, stop=None):
        body = self._body(messages, system, max_tokens, temperature, stop)
        with self._post(f"/v1beta/models/{self.model}:streamGenerateContent?alt=sse", body) as resp:
            for line in resp:
                line = line.decode().strip()
                if line.startswith("data:"):
                    text = self._text(json.loads(line[5:].strip()))
                    if text:
                        yield text


# --------------------------------------------------------------------------- #
# Composition: try one provider, fall back to the next
# --------------------------------------------------------------------------- #
class FallbackClient:
    """Tries each client in order; moves on only for retryable failures (outage, rate limit,
    unreachable server). Bad requests and auth errors are raised immediately."""

    provider = "fallback"

    def __init__(self, *clients: LLMClient):
        if not clients:
            raise ValueError("FallbackClient needs at least one client")
        self.clients = clients
        self.model = clients[0].model

    def chat(self, messages, **kw) -> ChatResponse:
        last: LLMError | None = None
        for c in self.clients:
            try:
                return c.chat(messages, **kw)
            except LLMError as e:
                if not e.retryable:
                    raise
                last = e
        raise last  # type: ignore[misc]

    def stream(self, messages, **kw) -> Iterator[str]:
        last: LLMError | None = None
        for c in self.clients:
            started = False
            try:
                for chunk in c.stream(messages, **kw):
                    started = True
                    yield chunk
                return
            except LLMError as e:
                if started or not e.retryable:  # never splice two models' output together
                    raise
                last = e
        raise last  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
_PROVIDERS: dict[str, type[_HTTPClient]] = {
    "anthropic": AnthropicClient, "gemini": GeminiClient, "ollama": OllamaClient}


def create_client(spec: str, **kwargs) -> LLMClient:
    """Build a client from "provider:model", e.g. "ollama:llama3.2:3b" or
    "anthropic:claude-sonnet-5-5". The model part is optional ("ollama")."""
    provider, _, model = spec.partition(":")
    cls = _PROVIDERS.get(provider.lower())
    if cls is None:
        raise ValueError(f"unknown provider {provider!r}; expected one of {sorted(_PROVIDERS)}")
    return cls(model, **kwargs) if model else cls(**kwargs)