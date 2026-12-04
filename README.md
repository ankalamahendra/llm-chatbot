# End-to-End LLM Conversational AI Application

A modular, full-stack conversational AI web application built with **FastAPI**, **Streamlit**, **SQLAlchemy**, and **FAISS**. It provides a ChatGPT-style interface supporting multi-session persistent memory, Server-Sent Events (SSE) token streaming, configurable AI personalities, and Retrieval-Augmented Generation (RAG) for document-grounded Q&A.

**Live Demo:** [llm-chatbo-84zq5yv4sw783rcnkrvrld.streamlit.app](https://llm-chatbo-84zq5yv4sw783rcnkrvrld.streamlit.app/)

---

## Key Features

- **Conversational AI Interface:** ChatGPT-style Streamlit UI with real-time token streaming via SSE, multiple independent chat sessions, and configurable AI personalities (`default`, `tutor`, `coder`, `concise`, plus custom system prompts).
- **Persistent Conversation Memory:** SQLAlchemy ORM persistence (SQLite by default, PostgreSQL-compatible) storing conversations, messages, token counts, and running summaries.
- **Sliding Context Window & Summarization:** Maintains recent message history (`MAX_HISTORY_MESSAGES`) while automatically summarizing older turns via the LLM to stay within context limits.
- **RAG Document Q&A:** Upload `.pdf` or `.txt` files (up to 10 MB), extract and chunk text (`RecursiveCharacterTextSplitter`), generate embeddings (OpenAI or Hugging Face Sentence Transformers), index into a persistent `FAISS` vector store, and answer questions with source/page citations and similarity scores.
- **FastAPI Backend & Validation:** Clean REST API with Pydantic v2 schemas, structured exception handling, and automatic retry logic on rate-limit, timeout, and connection errors.
- **Export & Usage Tracking:** Per-turn and per-session token usage tracking, plus conversation export in **Markdown** and **JSON**.
- **Flexible Deployment & Testing:** Supports decoupled FastAPI + Streamlit, single-process standalone Streamlit Cloud mode (with browser-scoped session isolation and configurable demo quota), Docker / Docker Compose, and an offline `pytest` suite.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Streamlit (`st.write_stream`), `httpx` |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, Server-Sent Events (`StreamingResponse`) |
| **LLM Integration** | OpenAI Python SDK (OpenAI-compatible `base_url` for OpenAI, Groq, Ollama, etc.), `tiktoken` |
| **Database & ORM** | SQLAlchemy 2.0, SQLite (default), PostgreSQL support |
| **RAG & Vector Search** | FAISS (`IndexFlatIP`), `pypdf`, `langchain-text-splitters`, `sentence-transformers`, OpenAI Embeddings |
| **Testing & Packaging** | Pytest (`streamlit.testing.v1.AppTest`, FastAPI `TestClient`), Docker, Docker Compose, `python-dotenv` |

---

## System Architecture

```mermaid
flowchart LR
    User["User (Browser)"] --> UI["Streamlit UI<br/>(frontend/app.py)"]
    UI -->|HTTP / SSE Mode| HTTPClient["BackendAPIClient<br/>(frontend/api_client.py)"]
    UI -->|Standalone Mode| LocalClient["LocalBackendClient<br/>(frontend/api_client.py)"]

    HTTPClient -->|REST + SSE| API["FastAPI App<br/>(backend/main.py & routes/)"]
    API --> ChatSvc["ChatService<br/>(backend/services/chat_service.py)"]
    LocalClient --> ChatSvc

    ChatSvc --> MemSvc["MemoryService<br/>(backend/services/memory_service.py)"]
    ChatSvc --> LLMSvc["LLMService<br/>(backend/services/llm_service.py)"]
    ChatSvc --> RAG["RAGRetriever<br/>(rag/retriever.py)"]

    MemSvc --> DB[("SQLAlchemy ORM<br/>SQLite / PostgreSQL")]
    RAG --> Embed["EmbeddingService<br/>(OpenAI / HuggingFace)"]
    RAG --> FAISS[("FAISS IndexFlatIP<br/>+ metadata.json")]
    LLMSvc --> LLMAPI["OpenAI-Compatible LLM API"]
```

---

## Conversation & Memory Workflow

1. Every chat turn passes through `ChatService.send_message` or `ChatService.stream_message`.
2. `MemoryService` loads or creates the session in `SQLAlchemySessionStore` (`conversations` and `messages` tables).
3. Context is assembled from the resolved system prompt (personality preset or custom prompt), any prior running conversation summary, optional RAG context, and the most recent `MAX_HISTORY_MESSAGES` turns.
4. After the assistant responds, token counts are persisted and `summarize_if_needed` compresses older turns into `ConversationModel.summary` once the unsummarized history grows past the window threshold.

---

## RAG Workflow

1. **Ingestion (`POST /upload`):** Accepts `.pdf` and `.txt` files (10 MB limit), validates extensions, and stores files under `data/uploads/`.
2. **Loading & Chunking:** `rag/document_loader.py` extracts text (`pypdf.PdfReader` page-by-page for PDFs; multi-encoding decoding for TXT). `rag/text_splitter.py` splits documents using `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`).
3. **Embedding & Indexing:** `rag/embeddings.py` generates L2-normalized vectors via OpenAI Embeddings or Hugging Face `SentenceTransformer` (`all-MiniLM-L6-v2` fallback). `rag/vector_store.py` stores vectors in `faiss.IndexFlatIP` (`index.faiss`) alongside `metadata.json`.
4. **Retrieval & Grounding:** When `use_rag=True`, `RAGRetriever` fetches the top-`k` chunks (`TOP_K_RESULTS=4`), injects grounded context into the prompt, and returns source filenames, page numbers, and similarity scores with the response.

---

## Project Structure

```text
llm-chatbot/
├── backend/
│   ├── database/
│   │   ├── db.py                  # SQLAlchemy engine, SessionLocal, init_db
│   │   ├── models.py              # ConversationModel & MessageModel ORM tables
│   │   └── repository.py          # SQLAlchemySessionStore implementation
│   ├── models/
│   │   └── schemas.py             # Pydantic v2 request & response schemas
│   ├── routes/
│   │   ├── chat.py                # POST /chat, POST /chat/stream (SSE)
│   │   ├── conversations.py       # CRUD, clear, and Markdown/JSON export
│   │   ├── documents.py           # POST /upload, GET /documents
│   │   └── health.py              # GET /health
│   ├── services/
│   │   ├── chat_service.py        # Orchestrates memory, RAG, and LLM calls
│   │   ├── llm_service.py         # OpenAI-compatible SDK client with retries
│   │   ├── memory_service.py      # Sliding window, summarization, export
│   │   └── prompts.py             # Built-in AI personality definitions
│   ├── utils/
│   │   ├── config.py              # Environment-backed Settings dataclass
│   │   ├── exceptions.py          # Structured ChatbotError hierarchy
│   │   └── logger.py              # Application logging configuration
│   ├── dependencies.py            # Singleton service providers
│   └── main.py                    # FastAPI app factory & lifespan startup
├── frontend/
│   ├── api_client.py              # HTTP/SSE BackendAPIClient & LocalBackendClient
│   └── app.py                     # Streamlit UI, session isolation & demo quota
├── rag/
│   ├── document_loader.py         # PDF and TXT loaders
│   ├── embeddings.py              # OpenAI & Hugging Face embedding providers
│   ├── retriever.py               # End-to-end ingestion & context builder
│   ├── text_splitter.py           # Recursive text chunking
│   └── vector_store.py            # Persistent FAISS IndexFlatIP wrapper
├── tests/
│   ├── conftest.py                # Offline FakeLLMService & FakeEmbeddingService fixtures
│   ├── test_api.py                # FastAPI endpoint & LocalBackendClient tests
│   ├── test_frontend_safeguards.py# Streamlit AppTest session isolation & quota tests
│   ├── test_memory.py             # Sliding window, summarization & export tests
│   └── test_rag.py                # Loader, splitter, FAISS & retriever tests
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── pytest.ini
├── requirements.txt
├── start_container.py             # Unified container launcher (Uvicorn + Streamlit)
└── start_local.bat                # Windows local startup script
```

---

## Installation and Setup

### Prerequisites
- Python 3.12+ (or Docker & Docker Compose)
- An OpenAI-compatible API key (OpenAI, Groq, Ollama, etc.)

### Local Installation

```bash
git clone https://github.com/ankalamahendra/llm-chatbot.git
cd llm-chatbot

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Environment Configuration

Copy `.env.example` to `.env` and configure your credentials and provider settings:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | `your_openai_api_key_here` | API key for OpenAI or compatible LLM provider |
| `LLM_BASE_URL` | *(empty)* | Optional custom base URL (e.g., Ollama `http://localhost:11434/v1` or Groq) |
| `LLM_MODEL` | `gpt-4o-mini` | Chat completion model identifier |
| `MAX_HISTORY_MESSAGES` | `12` | Recent message window before summarization |
| `DATABASE_URL` | `sqlite:///./data/chatbot.db` | SQLAlchemy connection URL (SQLite or PostgreSQL) |
| `EMBEDDING_PROVIDER` | `openai` | `openai` or `huggingface` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model name (`all-MiniLM-L6-v2` fallback for HF) |
| `VECTOR_STORE_DIR` | `./data/faiss_index` | Directory for persisted FAISS index and metadata |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | RAG text chunking parameters |
| `TOP_K_RESULTS` | `4` | Number of retrieved document chunks per query |
| `BACKEND_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit client |

> **Security Note:** `.env`, SQLite databases, uploaded files, and FAISS indices are excluded from version control via `.gitignore`.

---

## Running the Application

### Option 1: Separate Backend and Frontend Processes

Start the FastAPI backend:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal, start the Streamlit UI:
```bash
streamlit run frontend/app.py --server.port 8501
```

- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Interactive Docs (Swagger):** `http://127.0.0.1:8000/docs`

### Option 2: Unified Launcher / Windows Script

- **Cross-platform launcher (starts both FastAPI and Streamlit):**
  ```bash
  python start_container.py
  ```
- **Windows:** Double-click or run `start_local.bat`.

### Option 3: Standalone Streamlit Mode

When `STANDALONE_MODE=true` (or when deployed directly to Streamlit Community Cloud without a separate backend container), `frontend/app.py` automatically falls back to `LocalBackendClient`, enabling browser-scoped session isolation and a configurable per-session demo quota (`DEMO_MAX_MESSAGES_PER_SESSION`, default `20`).

---

## API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check and configured model name |
| `POST` | `/chat` | Send a message and receive a complete JSON response with token usage and RAG sources |
| `POST` | `/chat/stream` | Stream assistant tokens over Server-Sent Events (`text/event-stream`) |
| `GET` | `/conversations` | List saved conversation summaries |
| `GET` | `/conversations/{session_id}` | Retrieve full conversation messages and summary |
| `POST` | `/conversations/{session_id}/clear` | Clear messages in a session while retaining the session |
| `DELETE` | `/conversations/{session_id}` | Delete a conversation session |
| `GET` | `/conversations/{session_id}/export` | Export conversation as `markdown` or `json` (`?fmt=markdown\|json`) |
| `POST` | `/upload` | Upload and index a `.pdf` or `.txt` file into FAISS |
| `GET` | `/documents` | List currently indexed RAG documents |

**Example `POST /chat` Request:**
```json
{
  "message": "Summarize the uploaded architecture document.",
  "session_id": null,
  "personality": "concise",
  "use_rag": true
}
```

---

## Testing

The test suite runs completely offline using deterministic `FakeLLMService` and `FakeEmbeddingService` fixtures in `tests/conftest.py` (no live API key required):

```bash
pytest -v
```

Test coverage across modules:
- `tests/test_api.py`: FastAPI REST/SSE routes and `LocalBackendClient` parity
- `tests/test_memory.py`: Sliding context window, LLM summarization, and Markdown/JSON export
- `tests/test_rag.py`: Document loading, chunking, FAISS persistence, and similarity retrieval
- `tests/test_frontend_safeguards.py`: Streamlit `AppTest` verification for browser session isolation and demo message limits

---

## Docker Deployment

### Docker Compose (Recommended for Multi-Service Setup)
```bash
docker compose up --build
```
- Backend API available at `http://localhost:8000`
- Streamlit UI available at `http://localhost:8501`
- Persistent data mounted to `./data`

### Single-Container Image (`Dockerfile`)
```bash
docker build -t llm-chatbot .
docker run --env-file .env -p 7860:7860 llm-chatbot
```
Runs `start_container.py` under a non-root user (`uid=1000`), launching FastAPI on an internal port and exposing Streamlit on port `7860`.

---

## Future Improvements

- Multi-user authentication and per-user isolated vector stores
- Hybrid search combining BM25 keyword retrieval with FAISS semantic similarity
- Automated RAG evaluation metrics (faithfulness and context relevance)
- Support for additional document formats (`.docx`, `.md`, `.csv`)

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
