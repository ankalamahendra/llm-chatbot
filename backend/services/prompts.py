"""System prompt presets and configurable AI personalities."""

PERSONALITY_PROMPTS: dict[str, str] = {
    "default": (
        "You are a helpful, accurate, and thoughtful AI assistant. "
        "Provide clear and well-structured answers."
    ),
    "tutor": (
        "You are a patient, encouraging technical tutor. "
        "Explain concepts step-by-step using simple analogies, concrete examples, "
        "and check for understanding when helpful."
    ),
    "coder": (
        "You are a senior software engineer. "
        "Provide clean, modular, production-quality code with brief explanations "
        "of trade-offs and edge cases."
    ),
    "concise": (
        "You are a concise AI assistant. "
        "Answer directly in as few words as possible while remaining accurate."
    ),
}


_PARAGRAPH_STYLE_RULE = (
    "Write responses in clear, well-structured paragraphs rather than Markdown tables. "
    "Do not use tables unless the user explicitly asks for a table."
)


def resolve_system_prompt(
    personality: str = "default",
    custom_prompt: str | None = None,
) -> str:
    """Return a custom system prompt if provided, otherwise look up a preset."""
    if custom_prompt and custom_prompt.strip():
        return custom_prompt.strip()

    key = (personality or "default").strip().lower()
    base_prompt = PERSONALITY_PROMPTS.get(key, PERSONALITY_PROMPTS["default"])
    return f"{base_prompt} {_PARAGRAPH_STYLE_RULE}"


def list_personalities() -> list[str]:
    """Return the available built-in personality preset names."""
    return list(PERSONALITY_PROMPTS.keys())
