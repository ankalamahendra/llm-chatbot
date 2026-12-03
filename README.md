# End-to-End LLM-Based Conversational AI Application

A modular, production-style conversational AI web application built with **FastAPI**, **Streamlit**, **SQLAlchemy (SQLite / PostgreSQL)**, **OpenAI-compatible LLMs**, and **FAISS Retrieval-Augmented Generation (RAG)**.

---

## Features

- **ChatGPT-Style Web Interface (Streamlit):** Distinct user/assistant message bubbles, live token streaming, loading indicators, sidebar session switcher, and clear/delete controls.
- **Multi-Session Memory & Running Summarization:** Maintains independent chat sessions, passes recent turns as context for follow-up questions, and automatically summarizes older messages into a running summary when conversations exceed `MAX_HISTORY_MESSAGES`.
- **Persistent Database Storage:** Stores conversations, timestamped messages, summaries, and token totals in SQLite by default (with zero-code upgrade to PostgreSQL via `DATABASE_URL`).
- **Configurable AI Personalities & System Prompts:** Built-in personas (`default`, `tutor`, `coder`, `concise`) plus custom system prompt overrides.
- **Token Usage Tracking & Export:** Tracks per-turn and cumulative session token counts, and exports transcripts as Markdown or JSON.
- **Document Q&A (RAG):** Upload `.pdf` or `.txt` files, extract text, split into overlapping chunks, generate embeddings (OpenAI or local Sentence Transformers), store vectors in FAISS, and generate grounded answers with source citations.
- **Resilient LLM Integration:** Retry with exponential backoff on transient rate limits/timeouts and structured HTTP error mapping.

---

## System Architecture

### Standard Conversation Flow

```text
User ──▶ Streamlit Frontend (frontend/app.py)
           │  HTTP / SSE (/chat, /chat/stream)
           ▼
         FastAPI Backend (backend/main.py)
           │
           ├──▶ MemoryService + SQLAlchemy (SQLite / PostgreSQL)
           │      └─ Loads running summary + recent sliding window
           │
           └──▶ LLMService (OpenAI API or local OpenAI-compatible server)
                  └─ Streams tokens / returns response + token usage
```

### Document Q&A (RAG) Flow

```text
Upload PDF/TXT (/upload)
  ──▶ document_loader.py (Extract text & page numbers)
  ──▶ text_splitter.py (Chunk with overlap)
  ──▶ embeddings.py (OpenAI or HuggingFace Sentence Transformers)
  ──▶ vector_store.py (Persist FAISS IndexFlatIP + metadata.json)

User Question (use_rag=True)
  ──▶ retriever.py (Embed query → Top-k cosine similarity search)
  ──▶ Inject excerpts into system context → LLM grounded answer + citations
```

---

## Project Structure

```text
llm-chatbot/
├── backend/
│   ├── main.py                  # FastAPI app factory, CORS, lifespan DB init, error handlers
│   ├── dependencies.py          # Cached service dependency injection
│   ├── routes/
│   │   ├── health.py            # GET /health
│   │   ├── chat.py              # POST /chat, POST /chat/stream (SSE)
│   │   ├── conversations.py     # CRUD, clear, and Markdown/JSON export endpoints
│   │   └── documents.py         # POST /upload, GET /documents
│   ├── services/
│   │   ├── llm_service.py       # OpenAI-compatible client, streaming, retries, usage tracking
│   │   ├── memory_service.py    # SessionStore contract, sliding window, summarization, export
│   │   ├── chat_service.py      # Orchestrates LLM, memory, and optional RAG retrieval
│   │   └── prompts.py           # Personality presets and custom system prompt resolution
│   ├── models/
│   │   └── schemas.py           # Pydantic v2 request/response validation schemas
│   ├── database/
│   │   ├── db.py                # SQLAlchemy engine, SessionLocal, init_db
│   │   ├── models.py            # ConversationModel & MessageModel ORM tables
│   │   └── repository.py        # SQLAlchemySessionStore implementation
│   └── utils/
│       ├── config.py            # Environment settings loaded via python-dotenv
│       ├── exceptions.py        # Custom application exceptions with HTTP status codes
│       └── logger.py            # Structured stdout logging
├── frontend/
│   ├── app.py                   # Streamlit chat UI
│   └── api_client.py            # Typed HTTP & SSE client for FastAPI
├── rag/
│   ├── document_loader.py       # PDF (pypdf) and TXT text extraction
│   ├── text_splitter.py         # RecursiveCharacterTextSplitter chunking
│   ├── embeddings.py            # OpenAI & SentenceTransformer embeddings
│   ├── vector_store.py          # Persistent FAISS vector index + metadata
│   └── retriever.py             # Ingestion & similarity context builder
├── tests/
│   ├── conftest.py              # Offline FakeLLM, FakeEmbeddings & temp SQLite fixtures
│   ├── test_memory.py           # Memory, summarization, SQLite & export tests
│   ├── test_rag.py              # Document loading, splitting, FAISS & retrieval tests
│   └── test_api.py              # FastAPI REST, SSE streaming & upload validation tests
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Prerequisites & Local Setup

- **Python 3.10+** (tested with Python 3.12)
- **LLM Provider** (choose one):
  - An **OpenAI API key**, or
  - A local OpenAI-compatible server such as **Ollama** (`http://localhost:11434/v1`)

### 1. Create Virtual Environment & Install Dependencies

```powershell
cd llm-chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your credentials:

- **Option A — OpenAI API:**
  ```env
  OPENAI_API_KEY=sk-your-key-here
  LLM_BASE_URL=
  LLM_MODEL=gpt-4o-mini
  EMBEDDING_PROVIDER=openai
  EMBEDDING_MODEL=text-embedding-3-small
  ```
- **Option B — Local Open-Source LLM (e.g., Ollama):**
  ```env
  OPENAI_API_KEY=ollama
  LLM_BASE_URL=http://localhost:11434/v1
  LLM_MODEL=llama3.1
  EMBEDDING_PROVIDER=huggingface
  EMBEDDING_MODEL=all-MiniLM-L6-v2
  ```

---

## Running the Application

Open two terminals inside `llm-chatbot` (with `.venv` activated):

**Terminal 1 — FastAPI Backend:**
```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Streamlit Frontend:**
```powershell
streamlit run frontend/app.py
```
- Web UI: `http://localhost:8501`

---

## API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check backend readiness and configured model |
| `POST` | `/chat` | Send a prompt and receive a JSON response |
| `POST` | `/chat/stream` | Stream response tokens as Server-Sent Events (`text/event-stream`) |
| `GET` | `/conversations` | List all saved conversations |
| `GET` | `/conversations/{session_id}` | Fetch full transcript, summary, and token counts |
| `DELETE` | `/conversations/{session_id}` | Permanently delete a conversation |
| `POST` | `/conversations/{session_id}/clear` | Clear messages while retaining the session ID |
| `GET` | `/conversations/{session_id}/export?fmt=markdown` | Export conversation as `markdown` or `json` |
| `POST` | `/upload` | Upload and index a `.pdf` or `.txt` file into FAISS |
| `GET` | `/documents` | List filenames currently indexed in FAISS |

### Example `POST /chat` Request & Response

```json
// Request
{
  "message": "Summarize my warranty document.",
  "session_id": null,
  "personality": "concise",
  "use_rag": true
}

// Response
{
  "session_id": "2c8a1f3d-...",
  "reply": "Hardware defects are covered for 24 months.",
  "model": "gpt-4o-mini",
  "usage": {
    "prompt_tokens": 185,
    "completion_tokens": 12,
    "total_tokens": 197
  },
  "session_total_tokens": 197,
  "sources": ["policy.txt"]
}
```

---

## Running Tests

The automated test suite runs completely offline using deterministic fakes and temporary SQLite/FAISS storage:

```powershell
pytest -v
```

---

## Deployment

### Option 1: Docker Compose (Recommended)

Ensure `.env` is configured in `llm-chatbot/`, then run:

```bash
docker compose up --build -d
```

- FastAPI Backend: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`
- Persistent SQLite database, uploads, and FAISS indices are stored in `./data`.

### Option 2: Production Process + PostgreSQL Upgrade

1. Install PostgreSQL driver: `pip install psycopg2-binary`
2. Set `DATABASE_URL=postgresql+psycopg2://user:password@host:5432/chatbot_db` in `.env`.
3. Run FastAPI with multiple workers (`uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 2`) behind a reverse proxy (Nginx/Caddy) and run Streamlit (`streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0`).

---

### Option 3: Streamlit Community Cloud (Free 24/7 Cloud Hosting)

`frontend/app.py` automatically runs in standalone in-process mode (`LocalBackendClient`) when `BACKEND_URL` is unset or `STANDALONE_MODE=true`.

1. Push this repository to GitHub (`main` branch).
2. Open [share.streamlit.io](https://share.streamlit.io/), click **Create app**, and select:
   - **Repository:** `ankalamahendra/llm-chatbot`
   - **Branch:** `main`
   - **Main file path:** `frontend/app.py`
3. Under **Advanced settings → Secrets**, paste your configuration:
   ```toml
   STANDALONE_MODE = "true"
   OPENAI_API_KEY = "your-api-key-here"
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "openai/gpt-oss-20b"
   EMBEDDING_PROVIDER = "huggingface"
   EMBEDDING_MODEL = "all-MiniLM-L6-v2"
   ```
4. Under **Settings → Sharing**, set the app to **Private** (only authorized emails can access it).

---

## Publishing to GitHub

1. Install [Git for Windows](https://git-scm.com/downloads/win) if not already installed.
2. Create an empty repository named `llm-chatbot` under [https://github.com/ankalamahendra](https://github.com/ankalamahendra).
3. Verify `.env` and `data/` are ignored by `.gitignore`, then initialize and push:
   ```powershell
   cd llm-chatbot
   git init
   git add .
   git status   # Confirm .env and *.db do NOT appear
   git commit -m "Initial commit: End-to-End LLM Conversational AI Application"
   git branch -M main
   git remote add origin https://github.com/ankalamahendra/llm-chatbot.git
   git push -u origin main
   ```

---

## Author

- GitHub: [@ankalamahendra](https://github.com/ankalamahendra)
