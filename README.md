# JUDICA — Supreme Court Precedent Intelligence Platform

An AI-powered Indian Supreme Court legal research and judicial analytics platform covering **9,986 verified Supreme Court judgments** (`460,206` indexed semantic passages, **2000–2026**). Built with **FastAPI**, **React 18 + Vite + Tailwind CSS**, **ChromaDB**, **SQLite FTS5**, **BGE embeddings + Cross-Encoder reranking**, and a **zero-retry Google Gemini + OpenRouter failover cascade**.

---

## Features

- **5-Stage Hybrid Retrieval Pipeline**:
  1. `BAAI/bge-base-en-v1.5` (`768-D`) dense query embedding
  2. On-disk SQLite FTS5 BM25 keyword search (`0 MB` extra heap RAM)
  3. ChromaDB HNSW cosine vector search (with optional year-range filtering)
  4. Reciprocal Rank Fusion (`40%` BM25 + `60%` Dense Vector)
  5. `BAAI/bge-reranker-base` Cross-Encoder reranking (prioritized latest-to-older)
- **Intent-Aware Routing (`DIRECT_LLM_CONTEXT` vs. `RETRIEVE_PRECEDENTS`)**:
  - Dedicated 4-model Router pool (`2` Gemini Flash Lite + `2` OpenRouter free models) separates direct counsel/follow-ups from full precedent retrieval queries.
- **Zero-Retry Multi-Provider LLM Cascade (`max_retries=0`)**:
  - Prioritizes Google Gemini models first, then falls back seamlessly to OpenRouter (`nvidia/nemotron-3-ultra-550b-a55b:free`, `baidu/ernie-5.5-flash-preview:free`, etc.) with automatic per-model cooldowns so rate-limited/exhausted endpoints don't waste quota or latency.
- **Judicial Analytics Dashboard**:
  - Practice Area Breakdown by Year (`2000–2025`, Stacked Bar / Share % / Trend Lines), Practice Area Distribution (Donut / Bar), and Field-Wise Adjudication Time Span inspection, served in `0 ms` from `judica_analytics_cache.json`.
- **Persistent Multi-Turn Chat History**:
  - Stored locally in SQLite (`judica_history.db`) with expandable 5-stage pipeline provenance and citation drawer.

---

## Teammate Setup Guide

### 1. Prerequisites
- **Python 3.12** (recommended)
- **Node.js 18+** & `npm`

### 2. Backend Setup
```bash
# Create & activate virtual environment
py -3.12 -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Frontend Setup
```bash
npm --prefix frontend install
```

### 4. Configure API Keys (`.env`)
Copy `.env.example` to `.env` and add your keys:
```bash
copy .env.example .env
```
Edit `.env`:
- Set `GOOGLE_API_KEY` (from Google AI Studio)
- Set `OPENROUTER_API_KEY` (from OpenRouter — provides automatic fallback across free/configured models)

### 5. Vector Database (`chroma_legal_db/`)
Ensure the pre-built `chroma_legal_db/` directory (containing `chroma.sqlite3`) is placed in the project root, or ingest raw judgments with `ingest_local.py` / `ingest_pdfs.py`.

### 6. Run the Application

**Windows (One-Click):**
```bat
run_judica.bat
```
Or run manually in two terminals:
```bash
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React Frontend (http://localhost:3000)
npm --prefix frontend run dev
```

Open **http://localhost:3000** in your browser (API docs at **http://127.0.0.1:8000/docs**).

---

## Project Structure

```text
Judica/
├── server.py                      # FastAPI streaming RAG, analytics, and LLM pool API
├── legal_rag_system.py            # Retrieval pipeline, embeddings, zero-retry LLM factories
├── judica_analytics_cache.json    # Precomputed 9,986-case analytics payload
├── requirements.txt               # Python dependencies
├── run_judica.bat                 # Windows launcher (Backend :8000 + Frontend :3000)
├── .env.example                   # Template environment & model cascade configuration
├── ingest_local.py                # Local CPU-throttled judgment ingestion script
├── ingest_pdfs.py                 # General PDF/TXT/CSV ingestion pipeline
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Root navigation & chat/analytics layout
│   │   ├── services/api.js        # Backend & SSE API client
│   │   └── components/
│   │       ├── ChatView.jsx       # Streaming chat UI & pipeline transparency accordion
│   │       ├── Sidebar.jsx        # Persistent inquiry dossier sidebar
│   │       ├── SourceDrawer.jsx   # Precedent citation inspector drawer
│   │       └── AnalyticsDashboard.jsx # Recharts analytics & dossier export
│   ├── package.json
│   └── vite.config.js             # Proxies /api/* to http://127.0.0.1:8000
├── PROJECT_GUIDE.md
└── comparison.md
```
