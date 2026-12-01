"""Orchestrates multi-turn conversations across LLM, memory, and optional RAG."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from backend.services.llm_service import LLMResponse, LLMService, StreamChunk, TokenUsage
from backend.services.memory_service import ConversationSession, MemoryService
from backend.utils.exceptions import ChatbotError
from backend.utils.logger import get_logger
from rag.retriever import RAGRetriever

logger = get_logger(__name__)


@dataclass(frozen=True)
class ChatTurnResult:
    """Result of a single context-aware chat turn."""

    session_id: str
    reply: str
    model: str
    usage: TokenUsage
    session_total_tokens: int
    sources: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ChatStreamResult:
    """Streaming handle returned for SSE or terminal streaming."""

    session_id: str
    sources: list[str]
    chunks: Iterator[StreamChunk]


class ChatService:
    """High-level conversational engine combining LLM calls, memory, and RAG."""

    def __init__(
        self,
        llm_service: LLMService | None = None,
        memory_service: MemoryService | None = None,
        rag_retriever: RAGRetriever | None = None,
    ) -> None:
        self.llm = llm_service or LLMService()
        self.memory = memory_service or MemoryService()
        self.rag = rag_retriever

    def _resolve_context(
        self,
        user_message: str,
        use_rag: bool,
        extra_context: str | None,
    ) -> tuple[str | None, list[str]]:
        """Combine optional caller context with retrieved RAG document chunks."""
        context_parts: list[str] = []
        sources: list[str] = []

        if extra_context:
            context_parts.append(extra_context)

        if use_rag and self.rag is not None:
            rag_context, sources = self.rag.build_rag_context(user_message)
            if rag_context:
                context_parts.append(rag_context)

        combined = "\n\n".join(context_parts) if context_parts else None
        return combined, sources

    def send_message(
        self,
        user_message: str,
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        extra_context: str | None = None,
        use_rag: bool = False,
    ) -> ChatTurnResult:
        """Process a user message with session memory and optional RAG grounding."""
        session = self._prepare_session_turn(
            user_message=user_message,
            session_id=session_id,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )

        combined_context, sources = self._resolve_context(
            user_message=user_message,
            use_rag=use_rag,
            extra_context=extra_context,
        )
        context_messages = self.memory.build_context_messages(
            session_id=session.session_id,
            extra_context=combined_context,
        )
        llm_response: LLMResponse = self.llm.generate_response(messages=context_messages)

        self.memory.add_message(
            session_id=session.session_id,
            role="assistant",
            content=llm_response.content,
            usage=llm_response.usage,
        )
        self.memory.summarize_if_needed(session.session_id, self.llm)
        updated_session = self.memory.get_session(session.session_id)

        return ChatTurnResult(
            session_id=updated_session.session_id,
            reply=llm_response.content,
            model=llm_response.model,
            usage=llm_response.usage,
            session_total_tokens=updated_session.total_tokens,
            sources=sources,
        )

    def stream_message(
        self,
        user_message: str,
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        extra_context: str | None = None,
        use_rag: bool = False,
    ) -> ChatStreamResult:
        """Stream an AI reply while recording history, RAG sources, and memory."""
        session = self._prepare_session_turn(
            user_message=user_message,
            session_id=session_id,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )

        combined_context, sources = self._resolve_context(
            user_message=user_message,
            use_rag=use_rag,
            extra_context=extra_context,
        )
        context_messages = self.memory.build_context_messages(
            session_id=session.session_id,
            extra_context=combined_context,
        )

        def _event_generator() -> Iterator[StreamChunk]:
            collected_parts: list[str] = []
            final_usage = TokenUsage()
            resolved_model: str | None = None

            for chunk in self.llm.stream_response(messages=context_messages):
                if chunk.model:
                    resolved_model = chunk.model
                if chunk.delta:
                    collected_parts.append(chunk.delta)
                    yield chunk
                if chunk.done:
                    final_usage = chunk.usage or TokenUsage()

            full_reply = "".join(collected_parts)
            self.memory.add_message(
                session_id=session.session_id,
                role="assistant",
                content=full_reply,
                usage=final_usage,
            )
            self.memory.summarize_if_needed(session.session_id, self.llm)

            yield StreamChunk(
                delta="",
                done=True,
                usage=final_usage,
                model=resolved_model,
            )

        return ChatStreamResult(
            session_id=session.session_id,
            sources=sources,
            chunks=_event_generator(),
        )

    def _prepare_session_turn(
        self,
        user_message: str,
        session_id: str | None,
        personality: str,
        custom_system_prompt: str | None,
    ) -> ConversationSession:
        """Resolve or create the session, apply updated prompt config, and record user input."""
        session = self.memory.get_or_create_session(
            session_id=session_id,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )
        self.memory.update_session_settings(
            session_id=session.session_id,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )

        self.memory.add_message(
            session_id=session.session_id,
            role="user",
            content=user_message,
        )
        return session


def run_memory_cli_chat() -> None:
    """Interactive multi-session CLI demo for memory testing."""
    print("=" * 64)
    print("Multi-Session Memory Chatbot (CLI Demo)")
    print("Commands: /new, /list, /switch <id>, /clear, /export, /quit")
    print("=" * 64)

    try:
        chat_service = ChatService()
    except ChatbotError as exc:
        print(f"Startup error: {exc.message}")
        return

    current_session = chat_service.memory.create_session()
    print(f"Active session: {current_session.session_id[:8]}...")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/new":
            current_session = chat_service.memory.create_session()
            print(f"Started new session: {current_session.session_id}")
            continue
        if user_input == "/list":
            for s in chat_service.memory.list_sessions():
                marker = "*" if s.session_id == current_session.session_id else " "
                print(
                    f"{marker} {s.session_id} | {s.title} | "
                    f"messages={len(s.messages)} | tokens={s.total_tokens}"
                )
            continue
        if user_input.startswith("/switch "):
            target_id = user_input.split(maxsplit=1)[1].strip()
            try:
                current_session = chat_service.memory.get_session(target_id)
                print(f"Switched to: {current_session.title} ({current_session.session_id})")
            except ChatbotError as exc:
                print(f"Error: {exc.message}")
            continue
        if user_input == "/clear":
            chat_service.memory.clear_session(current_session.session_id)
            print("Cleared current conversation history.")
            continue
        if user_input == "/export":
            print("\n" + chat_service.memory.export_conversation(current_session.session_id))
            continue

        print("AI: ", end="", flush=True)
        try:
            stream_result = chat_service.stream_message(
                user_message=user_input,
                session_id=current_session.session_id,
            )
            for chunk in stream_result.chunks:
                if chunk.delta:
                    print(chunk.delta, end="", flush=True)
                elif chunk.done and chunk.usage:
                    refreshed = chat_service.memory.get_session(current_session.session_id)
                    print(
                        f"\n[turn tokens={chunk.usage.total_tokens} | "
                        f"session total={refreshed.total_tokens}]"
                    )
        except Exception as exc:
            print(f"\n[Error] {exc}")


if __name__ == "__main__":
    run_memory_cli_chat()
