"""Core LLM integration service supporting standard and streaming responses."""

from collections.abc import Iterator
from dataclasses import dataclass
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from backend.services.prompts import list_personalities, resolve_system_prompt
from backend.utils.config import settings
from backend.utils.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMRateLimitError,
    LLMServiceError,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Transient exceptions that are safe to retry with exponential backoff
_RETRYABLE_ERRORS = (RateLimitError, APITimeoutError, APIConnectionError)


@dataclass(frozen=True)
class TokenUsage:
    """Tracks token consumption for a single LLM completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """Structured result returned by non-streaming LLM calls."""

    content: str
    model: str
    usage: TokenUsage


@dataclass(frozen=True)
class StreamChunk:
    """Single event emitted during streaming LLM generation."""

    delta: str
    done: bool = False
    usage: TokenUsage | None = None
    model: str | None = None


class LLMService:
    """Wrapper around the OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        max_retries: int = 3,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url if base_url is not None else settings.llm_base_url
        self.default_model = default_model or settings.llm_model
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds

        resolved_key = (api_key if api_key is not None else settings.openai_api_key).strip()
        # Local OpenAI-compatible servers (e.g., Ollama) do not require a real key
        if not resolved_key:
            if self.base_url:
                resolved_key = "local-llm"
            else:
                raise LLMConfigurationError(
                    "OPENAI_API_KEY is missing. Set it in .env or provide LLM_BASE_URL "
                    "for a local OpenAI-compatible server."
                )

        if resolved_key == "your_openai_api_key_here" and not self.base_url:
            raise LLMConfigurationError(
                "OPENAI_API_KEY in .env is still set to the placeholder value."
            )

        self.client = OpenAI(
            api_key=resolved_key,
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        )
        logger.info(
            "Initialized LLMService (model=%s, base_url=%s)",
            self.default_model,
            self.base_url or "https://api.openai.com/v1",
        )

    @staticmethod
    def _build_messages(
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        personality: str = "default",
    ) -> list[dict[str, str]]:
        """Prepend a resolved system prompt unless one is already present."""
        if not messages:
            raise LLMServiceError("Cannot call LLM with an empty message list.", status_code=400)

        if messages[0].get("role") == "system":
            return list(messages)

        resolved_system = resolve_system_prompt(
            personality=personality,
            custom_prompt=system_prompt,
        )
        return [{"role": "system", "content": resolved_system}, *messages]

    @staticmethod
    def _extract_usage(raw_usage: Any) -> TokenUsage:
        """Convert SDK usage metadata into a TokenUsage dataclass."""
        if raw_usage is None:
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(raw_usage, "total_tokens", 0) or 0,
        )

    @staticmethod
    def _map_api_error(exc: Exception) -> Exception:
        """Translate OpenAI SDK errors into application-specific exceptions."""
        if isinstance(exc, AuthenticationError):
            return LLMAuthenticationError("Authentication failed. Check your API key.")
        if isinstance(exc, RateLimitError):
            return LLMRateLimitError()
        if isinstance(exc, BadRequestError):
            return LLMServiceError(f"Invalid request to LLM: {exc}", status_code=400)
        if isinstance(exc, APITimeoutError):
            return LLMServiceError("LLM request timed out.", status_code=504)
        if isinstance(exc, APIConnectionError):
            return LLMServiceError(
                "Could not connect to the LLM endpoint. Verify network or LLM_BASE_URL.",
                status_code=502,
            )
        if isinstance(exc, APIError):
            return LLMServiceError(f"Upstream LLM API error: {exc}", status_code=502)
        return LLMServiceError(f"Unexpected LLM error: {exc}", status_code=500)

    def _call_with_retry(self, request_kwargs: dict[str, Any]) -> Any:
        """Execute a Chat Completions call with exponential backoff on transient errors."""
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**request_kwargs)
            except _RETRYABLE_ERRORS as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                wait_seconds = 2 ** (attempt - 1)
                logger.warning(
                    "Transient LLM error (%s). Retrying in %ss (attempt %s/%s)...",
                    type(exc).__name__,
                    wait_seconds,
                    attempt,
                    self.max_retries,
                )
                time.sleep(wait_seconds)
            except Exception as exc:
                logger.error("Non-retryable LLM error: %s", exc)
                raise self._map_api_error(exc) from exc

        logger.error("LLM request failed after %s attempts: %s", self.max_retries, last_error)
        raise self._map_api_error(last_error) from last_error

    def generate_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        personality: str = "default",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a complete response from the LLM in a single request."""
        target_model = model or self.default_model
        payload = self._build_messages(
            messages=messages,
            system_prompt=system_prompt,
            personality=personality,
        )

        request_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": payload,
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
        }

        completion = self._call_with_retry(request_kwargs)
        choice = completion.choices[0]
        content = choice.message.content or ""
        usage = self._extract_usage(getattr(completion, "usage", None))

        logger.info(
            "Generated response (model=%s, prompt_tokens=%s, completion_tokens=%s)",
            completion.model or target_model,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        return LLMResponse(
            content=content,
            model=completion.model or target_model,
            usage=usage,
        )

    def stream_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        personality: str = "default",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield incremental text chunks from the LLM, followed by a final usage chunk."""
        target_model = model or self.default_model
        payload = self._build_messages(
            messages=messages,
            system_prompt=system_prompt,
            personality=personality,
        )

        request_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": payload,
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        try:
            stream = self._call_with_retry(request_kwargs)
        except LLMServiceError as exc:
            # Some local OpenAI-compatible servers reject stream_options; retry without it
            if "stream_options" in str(exc):
                request_kwargs.pop("stream_options", None)
                stream = self._call_with_retry(request_kwargs)
            else:
                raise

        final_usage = TokenUsage()
        resolved_model = target_model

        try:
            for event in stream:
                if getattr(event, "model", None):
                    resolved_model = event.model
                if getattr(event, "usage", None):
                    final_usage = self._extract_usage(event.usage)
                if not getattr(event, "choices", None):
                    continue
                delta_text = event.choices[0].delta.content
                if delta_text:
                    yield StreamChunk(delta=delta_text, done=False, model=resolved_model)
        except Exception as exc:
            logger.error("Error while reading LLM stream: %s", exc)
            raise self._map_api_error(exc) from exc

        yield StreamChunk(delta="", done=True, usage=final_usage, model=resolved_model)


def run_basic_cli_chat() -> None:
    """Interactive single-turn CLI demo to test LLM connectivity before Phase 3 memory."""
    print("=" * 60)
    print("Basic LLM Chatbot (Phase 2 - Stateless Single-Turn Demo)")
    print(f"Available personalities: {', '.join(list_personalities())}")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    personality = input("Choose a personality [default]: ").strip() or "default"

    try:
        llm = LLMService()
    except LLMConfigurationError as exc:
        print(f"\nConfiguration error: {exc.message}")
        return

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        print("AI: ", end="", flush=True)
        try:
            for chunk in llm.stream_response(
                messages=[{"role": "user", "content": user_input}],
                personality=personality,
            ):
                if chunk.delta:
                    print(chunk.delta, end="", flush=True)
                elif chunk.done and chunk.usage:
                    print(
                        f"\n[tokens: prompt={chunk.usage.prompt_tokens}, "
                        f"completion={chunk.usage.completion_tokens}, "
                        f"total={chunk.usage.total_tokens}]"
                    )
        except Exception as exc:
            print(f"\n[Error] {exc}")


if __name__ == "__main__":
    run_basic_cli_chat()
