# GitRAG

RAG-based GitHub repository analysis platform. Point it at a public GitHub repository and ask natural-language questions about the codebase. Answers are grounded in the retrieved code, with file references.

> **Status:** early development. The backend can ingest a public GitHub repository; see the progress table below.

## Planned architecture

    React frontend --> FastAPI backend --> PostgreSQL (users, repos, chats)
                           |
                           +--> GitHub REST API (repository ingestion)
                           +--> OpenAI API (embeddings + answers)
                           +--> Pinecone (vector search)

## Tech stack

- **Backend:** Python 3.13, FastAPI, LangChain, GitHub REST API, OpenAI API, Pinecone
- **Frontend:** React (JavaScript, Vite)
- **Data and auth:** PostgreSQL, Google and GitHub OAuth2
- **DevOps:** Docker, Docker Compose, GitHub Actions

## Planned features

- Google and GitHub login with per-user data isolation
- Public repository ingestion with file filtering
- Code-aware chunking, embeddings, and vector search
- Chat interface with answers that cite files and snippets
- Docker setup and CI/CD pipeline

## Progress

| Milestone | Status |
| --- | --- |
| 1. Environment and GitHub setup | Done |
| 2. FastAPI backend running | Done |
| 3. React frontend running | Done |
| 4. GitHub ingestion (URL validation, file filtering, parallel download, POST /ingest) | Done |
| 5-12. Chunking, embeddings, RAG, chat UI, auth, Docker, CI/CD, deployment | Not started |

## Local setup

Requires Python 3.13, Node.js 20.19+ or 22.12+, and Git.

### Backend

    cd backend
    py -3.13 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m uvicorn app.main:app --reload

Check `http://127.0.0.1:8000/health` and the API docs at `http://127.0.0.1:8000/docs`.

### Frontend

    cd frontend
    npm install
    npm run dev

Open `http://localhost:5173/`.

### Environment variables

Copy `.env.example` to `.env` and fill in real values. Never commit `.env`.
