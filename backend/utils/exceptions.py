"""Custom exception classes for clean error propagation across layers."""


class ChatbotError(Exception):
    """Base exception for all application-specific errors."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class LLMConfigurationError(ChatbotError):
    """Raised when LLM API credentials or model settings are missing or invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)


class LLMAuthenticationError(ChatbotError):
    """Raised when the LLM provider rejects the configured API key."""

    def __init__(self, message: str = "Invalid LLM API key.") -> None:
        super().__init__(message, status_code=401)


class LLMRateLimitError(ChatbotError):
    """Raised when the LLM provider rate-limits requests after retries."""

    def __init__(
        self,
        message: str = "LLM rate limit exceeded. Please try again shortly.",
    ) -> None:
        super().__init__(message, status_code=429)


class LLMServiceError(ChatbotError):
    """Raised when an upstream LLM call fails due to network or API errors."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message, status_code=status_code)


class SessionNotFoundError(ChatbotError):
    """Raised when a requested conversation session does not exist."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"Conversation '{session_id}' was not found.", status_code=404)
