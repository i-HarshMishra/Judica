"""
Legal Case Precedent RAG System
================================
RAG pipeline for legal case law analysis using:
  - ChromaDB + BAAI/bge-base-en-v1.5 embeddings
  - BM25 (SQLite FTS5 on-disk) + Dense Vector hybrid search with Cross-Encoder reranking
  - Google Gemini for grounded generation
Compatible with Python 3.12 through Python 3.15.2.
"""

from __future__ import annotations

# ============================================================================
# IMPORTS & ENVIRONMENT SETUP
# ============================================================================

import os
import re
import sys
import time
import sqlite3
import textwrap
from pathlib import Path
from dotenv import load_dotenv

# Ensure .env takes precedence over stale shell env vars even when module is imported directly
load_dotenv(Path(__file__).with_name(".env"), override=True)

# Ensure TensorFlow doesn't trigger noisy logs when loading PyTorch/Transformers
os.environ["TRANSFORMERS_NO_TF"] = "1"

# Smart HuggingFace Offline Mode:
# If models are already downloaded into local cache, enable offline mode to prevent
# latency stalls and network checks. If not yet cached, allow online download for first run.
def _configure_hf_offline_mode():
    if "HF_HUB_OFFLINE" in os.environ:
        return
    hf_cache_dir = os.environ.get("HF_HOME")
    if not hf_cache_dir:
        hf_cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    else:
        hf_cache_dir = Path(hf_cache_dir)

    def _is_model_fully_cached(pattern: str) -> bool:
        if not hf_cache_dir.exists():
            return False
        for folder in hf_cache_dir.glob(pattern):
            if any(folder.rglob("*.safetensors")) or any(folder.rglob("pytorch_model.bin")):
                return True
        return False

    has_embed_model = _is_model_fully_cached("*bge-base-en-v1.5*")
    has_rerank_model = _is_model_fully_cached("*bge-reranker-base*")

    if has_embed_model and has_rerank_model:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

_configure_hf_offline_mode()

# PyTorch meta-tensor workaround (sentence-transformers + PyTorch compat)
try:
    import torch
    _original_module_to = torch.nn.Module.to

    def _safe_module_to(self, *args, **kwargs):
        try:
            return _original_module_to(self, *args, **kwargs)
        except (NotImplementedError, RuntimeError):
            device = args[0] if args else kwargs.get("device", "cpu")
            try:
                empty_self = self.to_empty(device="cpu")
                if str(device) != "cpu":
                    return _original_module_to(empty_self, *args, **kwargs)
                return empty_self
            except Exception:
                return _original_module_to(self, *args, **kwargs)

    torch.nn.Module.to = _safe_module_to
except ImportError:
    pass

import pandas as pd

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import ChatGoogleGenerativeAI
try:
    from langchain_openai import ChatOpenAI
except (ImportError, ModuleNotFoundError):
    ChatOpenAI = None

# Multi-version resilient imports for retrievers and query constructors
try:
    from langchain.retrievers import (
        ContextualCompressionRetriever,
        EnsembleRetriever,
    )
    from langchain.retrievers.document_compressors import CrossEncoderReranker
except (ImportError, ModuleNotFoundError):
    from langchain_classic.retrievers import (
        ContextualCompressionRetriever,
        EnsembleRetriever,
    )
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

try:
    from langchain.chains.query_constructor.base import AttributeInfo
    from langchain.retrievers.self_query.base import SelfQueryRetriever
except (ImportError, ModuleNotFoundError):
    try:
        from langchain.chains.query_constructor.schema import AttributeInfo
        from langchain.retrievers.self_query.base import SelfQueryRetriever
    except (ImportError, ModuleNotFoundError):
        from langchain_classic.chains.query_constructor.schema import AttributeInfo
        from langchain_classic.retrievers.self_query.base import SelfQueryRetriever


# ============================================================================
# CONFIGURATION
# ============================================================================

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
PRIMARY_LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_LLM_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
LLM_MODEL_NAME = PRIMARY_LLM_MODEL
LLM_TEMPERATURE = 0.0

DEFAULT_GOOGLE_ROUTER_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

DEFAULT_GOOGLE_SYNTHESIS_MODELS = [
    os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
    os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash"),
    "gemini-4-hydrogen",
]

DEFAULT_OPENROUTER_ROUTER_MODELS = [
    "nvidia/nemotron-3.5-lightning:free",
    "liquid/lfm-3-1.7b:free",
]

DEFAULT_OPENROUTER_SYNTHESIS_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "baidu/ernie-5.5-flash-preview:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "inclusionai/ling-3.2-flash:free",
]

# In-memory per-model cooldown tracker (prevents re-hammering daily-exhausted or 404 models)
# Maps canonical spec ("google:model" or "openrouter:vendor/model") -> {"until": float, "reason": str}
_MODEL_COOLDOWNS: dict[str, dict] = {}


def _split_csv_env(var_name: str, default_list: list[str] | None = None) -> list[str]:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return list(default_list or [])
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Normalize a model spec into (provider, model_id). Supports 'google:' and 'openrouter:' prefixes."""
    s = (spec or "").strip()
    if s.startswith("openrouter:"):
        return ("openrouter", s[len("openrouter:"):].strip())
    if s.startswith("google:"):
        return ("google", s[len("google:"):].strip())
    if "/" in s:
        return ("openrouter", s)
    return ("google", s)


def format_model_spec(spec: str) -> str:
    provider, model_id = parse_model_spec(spec)
    return f"{provider}:{model_id}"


def _dedupe_specs(specs: list[str]) -> list[str]:
    seen = set()
    out = []
    for s in specs:
        canon = format_model_spec(s)
        _, model_id = parse_model_spec(canon)
        if model_id and canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


def has_openrouter_key() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY", "").strip())


def has_google_key() -> bool:
    return bool(os.environ.get("GOOGLE_API_KEY", "").strip())


def get_router_models() -> list[str]:
    """
    Returns ordered list of canonical model specs reserved for Intent Routing
    (Pure LLM Context vs Embedding + Precedent Retrieval + LLM Synthesis).
    """
    specs: list[str] = []
    if has_google_key():
        g_router = _split_csv_env("GOOGLE_ROUTER_MODELS", DEFAULT_GOOGLE_ROUTER_MODELS)
        specs.extend(f"google:{parse_model_spec(m)[1]}" if not m.startswith("openrouter:") else m for m in g_router)
    if has_openrouter_key():
        or_router = _split_csv_env("OPENROUTER_ROUTER_MODELS", DEFAULT_OPENROUTER_ROUTER_MODELS)
        specs.extend(f"openrouter:{parse_model_spec(m)[1]}" if not m.startswith("google:") else m for m in or_router)
    return _dedupe_specs(specs)


def get_synthesis_models() -> list[str]:
    """
    Returns ordered list of canonical model specs for Response Generation.
    Order: Primary Google models -> OpenRouter fallback models (if OPENROUTER_API_KEY set).
    If OpenRouter is not configured, appends high-RPD Google backups at the tail.
    """
    specs: list[str] = []
    if has_google_key():
        g_synth = _split_csv_env("GOOGLE_SYNTHESIS_MODELS", DEFAULT_GOOGLE_SYNTHESIS_MODELS)
        # Ensure configured primary/fallback models appear first if set via GEMINI_MODEL/GEMINI_FALLBACK_MODEL
        ordered_g = [PRIMARY_LLM_MODEL, FALLBACK_LLM_MODEL, *g_synth]
        specs.extend(f"google:{parse_model_spec(m)[1]}" if not m.startswith("openrouter:") else m for m in ordered_g)

    or_synth = _split_csv_env("OPENROUTER_SYNTHESIS_MODELS", DEFAULT_OPENROUTER_SYNTHESIS_MODELS) if has_openrouter_key() else []
    if or_synth:
        specs.extend(f"openrouter:{parse_model_spec(m)[1]}" if not m.startswith("google:") else m for m in or_synth)
    elif has_google_key():
        # Emergency Google fallback before OpenRouter models are configured
        specs.extend(f"google:{m}" for m in DEFAULT_GOOGLE_ROUTER_MODELS)

    return _dedupe_specs(specs)


ROUTER_CASCADE_MODELS = get_router_models()
SYNTHESIS_CASCADE_MODELS = get_synthesis_models()
CASCADE_MODELS = SYNTHESIS_CASCADE_MODELS


def is_model_in_cooldown(spec: str) -> tuple[bool, str]:
    canon = format_model_spec(spec)
    entry = _MODEL_COOLDOWNS.get(canon)
    if not entry:
        return (False, "")
    now = time.time()
    if now >= entry["until"]:
        _MODEL_COOLDOWNS.pop(canon, None)
        return (False, "")
    remaining = int(entry["until"] - now)
    return (True, f"{entry['reason']} ({remaining}s remaining)")


def mark_model_cooldown(spec: str, err: Exception) -> int:
    """
    Assign a smart cooldown window after a failed single attempt (max_retries=0)
    so exhausted daily-quota models aren't re-hit on every query.
    Returns cooldown duration in seconds.
    """
    canon = format_model_spec(spec)
    err_str = str(err).lower()
    err_type = type(err).__name__.lower()

    if "404" in err_str or "not_found" in err_str or "does not exist" in err_str:
        ttl = 21600  # 6 hours for deprecated/missing model IDs
        reason = "404 Not Found"
    elif "401" in err_str or "403" in err_str or "invalid api key" in err_str or "authentication" in err_str:
        ttl = 300
        reason = "Auth error"
    elif "perday" in err_str or "per day" in err_str or "requestsperday" in err_str or "daily" in err_str:
        ttl = 1800  # 30 minutes for daily free-tier RPD exhaustion
        reason = "Daily RPD quota exhausted"
    elif "429" in err_str or "resource_exhausted" in err_str or "rate limit" in err_str:
        ttl = 65  # ~1 minute for RPM window reset
        reason = "Rate limit (429)"
    elif "503" in err_str or "unavailable" in err_str or "high demand" in err_str or "overloaded" in err_str:
        ttl = 45
        reason = "Provider overloaded (503)"
    elif "timeout" in err_type or "timed out" in err_str or isinstance(err, TimeoutError):
        ttl = 30
        reason = "Timeout"
    else:
        ttl = 30
        reason = type(err).__name__

    _MODEL_COOLDOWNS[canon] = {"until": time.time() + ttl, "reason": reason, "ttl": ttl}
    return ttl


def clear_model_cooldowns(short_only: bool = False):
    if not short_only:
        _MODEL_COOLDOWNS.clear()
        return
    now = time.time()
    for k in list(_MODEL_COOLDOWNS.keys()):
        if _MODEL_COOLDOWNS[k].get("ttl", 9999) <= 120 or _MODEL_COOLDOWNS[k]["until"] <= now:
            _MODEL_COOLDOWNS.pop(k, None)


def reload_llm_env() -> dict:
    """Reload .env variables, reset cooldowns, and refresh active model pools."""
    global PRIMARY_LLM_MODEL, FALLBACK_LLM_MODEL, LLM_MODEL_NAME
    global ROUTER_CASCADE_MODELS, SYNTHESIS_CASCADE_MODELS, CASCADE_MODELS

    load_dotenv(Path(__file__).with_name(".env"), override=True)
    PRIMARY_LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    FALLBACK_LLM_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
    LLM_MODEL_NAME = PRIMARY_LLM_MODEL
    clear_model_cooldowns(short_only=False)
    ROUTER_CASCADE_MODELS = get_router_models()
    SYNTHESIS_CASCADE_MODELS = get_synthesis_models()
    CASCADE_MODELS = SYNTHESIS_CASCADE_MODELS
    return get_llm_pool_status()


def get_llm_pool_status() -> dict:
    router_list = get_router_models()
    synth_list = get_synthesis_models()
    now = time.time()
    cooldowns = {}
    for k, v in list(_MODEL_COOLDOWNS.items()):
        if v["until"] > now:
            cooldowns[k] = {"reason": v["reason"], "remaining_seconds": int(v["until"] - now)}
        else:
            _MODEL_COOLDOWNS.pop(k, None)

    return {
        "google_configured": has_google_key(),
        "openrouter_configured": has_openrouter_key(),
        "openrouter_sdk_ready": ChatOpenAI is not None,
        "openrouter_base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "router_models": router_list,
        "synthesis_models": synth_list,
        "cooldowns": cooldowns,
        "max_retries_per_model": 0,
    }


def fetch_openrouter_models(api_key: str | None = None, free_only: bool = False) -> dict:
    """Query OpenRouter /api/v1/models without spending generation tokens."""
    import httpx

    key = (api_key or os.environ.get("OPENROUTER_API_KEY", "")).strip()
    if not key:
        return {"ok": False, "error": "OPENROUTER_API_KEY is not set in .env", "models": []}

    base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {key}"}
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{base_url}/models", headers=headers)
            resp.raise_for_status()
            payload = resp.json()
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "models": []}

    raw_models = payload.get("data", [])
    cleaned = []
    for m in raw_models:
        mid = m.get("id", "")
        arch = m.get("architecture") or {}
        out_mods = arch.get("output_modalities") or []
        if "audio" in out_mods and "text" not in out_mods:
            continue
        if "audio" in str(arch.get("modality", "")).split("->")[-1]:
            continue
        pricing = m.get("pricing") or {}
        is_free = str(pricing.get("prompt", "")) in ("0", "0.0") and str(pricing.get("completion", "")) in ("0", "0.0")
        if free_only and not is_free:
            continue
        cleaned.append({
            "id": mid,
            "name": m.get("name", mid),
            "context_length": m.get("context_length", 0),
            "is_free": is_free,
            "prompt_price": pricing.get("prompt"),
            "completion_price": pricing.get("completion"),
        })

    cleaned.sort(key=lambda x: (not x["is_free"], -(x["context_length"] or 0), x["id"]))
    return {
        "ok": True,
        "total_count": len(raw_models),
        "free_count": sum(1 for x in cleaned if x["is_free"]),
        "models": cleaned,
    }


def create_llm_for_spec(spec: str, temperature: float = LLM_TEMPERATURE, max_tokens: int | None = None):
    """
    Instantiate a strictly zero-retry LangChain chat model for either Google AI Studio
    or OpenRouter. Never passes short server deadlines to Google (avoids 400 Manually set deadline).
    """
    provider, model_id = parse_model_spec(spec)
    if provider == "openrouter":
        if ChatOpenAI is None:
            raise RuntimeError("langchain-openai is not installed in the active Python environment.")
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured.")
        base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        site_url = os.environ.get("OPENROUTER_SITE_URL", "http://localhost:3000").strip()
        app_name = os.environ.get("OPENROUTER_APP_NAME", "JUDICA Legal AI").strip()
        kwargs: dict = {
            "model": model_id,
            "api_key": key,
            "base_url": base_url,
            "temperature": temperature,
            "max_retries": 0,  # Strictly 1 request per model, zero retries
            "timeout": 45.0,
            "streaming": True,
            "default_headers": {
                "HTTP-Referer": site_url,
                "X-Title": app_name,
            },
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return ChatOpenAI(**kwargs)

    # Google AI Studio: timeout=None avoids Google's 400 "Manually set deadline is too short" error;
    # caller enforces non-blocking asyncio.timeout(...) on the client side instead.
    g_kwargs: dict = {
        "model": model_id,
        "temperature": temperature,
        "max_retries": 0,  # Strictly 1 request per model, zero retries
    }
    if max_tokens is not None:
        g_kwargs["max_output_tokens"] = max_tokens
    return ChatGoogleGenerativeAI(**g_kwargs)


def create_router_llm(temperature: float = 0.0):
    """
    Creates the dedicated zero-retry router cascade reserved for query intent routing.
    """
    models = get_router_models()
    llms = []
    for spec in models:
        try:
            llms.append(create_llm_for_spec(spec, temperature=temperature))
        except Exception:
            continue
    if not llms:
        raise RuntimeError("No router LLM models available (check GOOGLE_API_KEY / OPENROUTER_API_KEY).")
    if len(llms) > 1:
        return llms[0].with_fallbacks(llms[1:])
    return llms[0]


def create_gemini_llm(temperature: float = LLM_TEMPERATURE):
    """
    Creates the zero-retry multi-provider synthesis cascade (Google AI Studio -> OpenRouter fallback).
    """
    models = get_synthesis_models()
    llms = []
    for spec in models:
        try:
            llms.append(create_llm_for_spec(spec, temperature=temperature))
        except Exception:
            continue
    if not llms:
        raise RuntimeError("No synthesis LLM models available (check GOOGLE_API_KEY / OPENROUTER_API_KEY).")
    if len(llms) > 1:
        return llms[0].with_fallbacks(llms[1:])
    return llms[0]

CHROMA_PERSIST_DIR = "./chroma_legal_db"
CHROMA_COLLECTION_NAME = "legal_precedents"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

RETRIEVAL_TOP_K = 15
RERANK_TOP_N = 4

BM25_WEIGHT = 0.4
VECTOR_WEIGHT = 0.6


# ============================================================================
# EMBEDDINGS & VECTOR STORE
# ============================================================================

def create_embedding_model(device: str = None) -> HuggingFaceEmbeddings:
    """Initialize the sentence-transformer embedding model with optional GPU acceleration."""
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"[OK] Loaded embedding model: {EMBEDDING_MODEL_NAME} (device: {device})")
    return embedding_model


def load_vector_store(embedding_model: HuggingFaceEmbeddings) -> Chroma:
    """Load the persistent ChromaDB vector store."""
    persist_path = Path(CHROMA_PERSIST_DIR)

    if not persist_path.exists():
        err_msg = (
            f"ChromaDB directory not found at '{CHROMA_PERSIST_DIR}'.\n"
            "Please download the pre-embedded 'chroma_legal_db.zip' release or run 'ingest_pdfs.py'."
        )
        print(f"[!] {err_msg}")
        raise FileNotFoundError(err_msg)

    print(f"[i] Found existing ChromaDB at '{CHROMA_PERSIST_DIR}' — loading...")
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    collection_count = vector_store._collection.count()
    print(f"[OK] Loaded existing collection with {collection_count} vectors")
    return vector_store


# ============================================================================
# HYBRID RETRIEVAL PIPELINE (SQLite FTS5 + Dense Vector)
# ============================================================================

class SQLiteFtsRetriever(BaseRetriever):
    """High-performance on-disk keyword retriever using Chroma's internal SQLite FTS5 table (0 MB RAM)."""
    k: int = RETRIEVAL_TOP_K
    year_from: str = ""
    year_to: str = ""

    def _get_relevant_documents(self, query: str, **kwargs) -> list[Document]:
        clean_words = re.findall(r"\w+", query.lower())
        stopwords = {
            "what", "is", "the", "under", "for", "in", "and", "or", "a", "an",
            "of", "to", "by", "with", "on", "are", "how", "can", "may", "did", "was"
        }
        keywords = [w for w in clean_words if w not in stopwords and len(w) > 2]
        if not keywords:
            return []

        fts_expr = " OR ".join(keywords[:5])
        db_path = os.path.join(CHROMA_PERSIST_DIR, "chroma.sqlite3")
        if not os.path.exists(db_path):
            return []

        conn = sqlite3.connect(db_path, check_same_thread=False)
        cur = conn.cursor()
        docs = []
        try:
            year_conditions = []
            params = []
            if self.year_from:
                year_conditions.append("ym.string_value >= ?")
                params.append(self.year_from)
            if self.year_to:
                year_conditions.append("ym.string_value <= ?")
                params.append(self.year_to)

            if year_conditions:
                year_filter = " AND ".join(year_conditions)
                sql = f"""
                    SELECT e.id, fts.string_value, m.key, m.string_value, CAST(ym.string_value AS INTEGER) as case_year
                    FROM embedding_fulltext_search fts
                    JOIN embeddings e ON e.id = fts.rowid
                    JOIN embedding_metadata ym ON ym.id = e.id AND ym.key = 'date'
                        AND {year_filter}
                    LEFT JOIN embedding_metadata m ON m.id = e.id
                    WHERE embedding_fulltext_search MATCH ?
                    ORDER BY case_year DESC
                    LIMIT ?
                """
            else:
                sql = """
                    SELECT e.id, fts.string_value, m.key, m.string_value, CAST(COALESCE(ym.string_value, '2000') AS INTEGER) as case_year
                    FROM embedding_fulltext_search fts
                    JOIN embeddings e ON e.id = fts.rowid
                    LEFT JOIN embedding_metadata ym ON ym.id = e.id AND ym.key = 'date'
                    LEFT JOIN embedding_metadata m ON m.id = e.id
                    WHERE embedding_fulltext_search MATCH ?
                    ORDER BY case_year DESC
                    LIMIT ?
                """
            params.append(fts_expr)
            params.append(self.k * 4)
            cur.execute(sql, params)

            grouped = {}
            for row in cur.fetchall():
                doc_id, text, m_key, m_val = row[0], row[1], row[2], row[3]
                if doc_id not in grouped:
                    grouped[doc_id] = {"content": text, "metadata": {}}
                if m_key and m_val:
                    grouped[doc_id]["metadata"][m_key] = m_val

            for item in grouped.values():
                docs.append(Document(page_content=item["content"], metadata=item["metadata"]))

            # Prioritize latest judgment: sort retrieved documents strictly from latest to older
            def _extract_doc_year(d):
                m = d.metadata or {}
                dt = str(m.get("date", "") or "")
                yrs = re.findall(r'\b(20\d\d|19\d\d)\b', dt)
                if not yrs:
                    yrs = re.findall(r'\b(20\d\d|19\d\d)\b', m.get("case_name", ""))
                return int(yrs[0]) if yrs else 2000

            docs.sort(key=_extract_doc_year, reverse=True)
        except Exception as e:
            print("[!] SQLite FTS search error:", e)
        finally:
            conn.close()

        return docs[:self.k]

    async def _aget_relevant_documents(self, query: str, **kwargs) -> list[Document]:
        import asyncio
        return await asyncio.to_thread(self._get_relevant_documents, query, **kwargs)


def create_retrieval_pipeline(vector_store: Chroma) -> ContextualCompressionRetriever:
    """
    Build a three-stage hybrid retrieval pipeline:
    On-Disk Keyword (FTS5) + Vector (semantic) -> Ensemble -> Cross-Encoder Rerank
    """
    print("[*] Setting up on-disk keyword and vector retrieval pipeline...")
    bm25_retriever = SQLiteFtsRetriever(k=RETRIEVAL_TOP_K)

    # Stage 1b: Vector semantic retriever
    vector_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVAL_TOP_K},
    )

    # Stage 2: Ensemble (Reciprocal Rank Fusion)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[BM25_WEIGHT, VECTOR_WEIGHT],
    )

    # Stage 3: Cross-Encoder reranker
    cross_encoder = HuggingFaceCrossEncoder(
        model_name=RERANKER_MODEL_NAME,
        model_kwargs={"device": "cpu"},
    )

    compressor = CrossEncoderReranker(
        model=cross_encoder,
        top_n=RERANK_TOP_N,
    )

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever,
    )

    print(
        f"[OK] Hybrid retrieval pipeline ready: "
        f"BM25({BM25_WEIGHT}) + Vector({VECTOR_WEIGHT}) -> "
        f"Ensemble -> top-{RERANK_TOP_N} Cross-Encoder rerank"
    )
    return compression_retriever


# ============================================================================
# SELF-QUERY METADATA FILTERING (alternative retriever)
# ============================================================================

LEGAL_METADATA_FIELDS = [
    AttributeInfo(
        name="case_name",
        description="The name of the legal case (e.g., 'Plaintiff v. Defendant')",
        type="string",
    ),
    AttributeInfo(
        name="date",
        description="The date the court decision was issued, in YYYY-MM-DD format",
        type="string",
    ),
    AttributeInfo(
        name="court",
        description="The name of the court that issued the decision",
        type="string",
    ),
    AttributeInfo(
        name="summary",
        description="A brief summary of the case and its legal issues",
        type="string",
    ),
]

DOCUMENT_CONTENT_DESCRIPTION = (
    "Full text of legal court opinions, including holdings, reasoning, "
    "citations to prior case law, and disposition of the case."
)


def create_self_query_retriever(vector_store: Chroma) -> SelfQueryRetriever:
    """
    Create a Self-Query Retriever for automatic metadata filtering.
    Useful when users specify court names, date ranges, or case names.
    Uses Gemini 3.8 Flash with automatic Gemini 3.5 Flash fallback.
    """
    llm = create_gemini_llm(temperature=0.0)

    self_query_retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vector_store,
        document_contents=DOCUMENT_CONTENT_DESCRIPTION,
        metadata_field_info=LEGAL_METADATA_FIELDS,
        verbose=True,
    )

    print(f"[OK] Self-Query retriever ready: auto-filters by case_name, date, court, summary ({PRIMARY_LLM_MODEL} -> fallback: {FALLBACK_LLM_MODEL})")
    return self_query_retriever


# ============================================================================
# RAG CHAIN (LLM Generation)
# ============================================================================

LEGAL_SYSTEM_PROMPT = """\
You are a Senior Supreme Court Advocate and Precedent Intelligence Advisor specializing in Indian Law.
Your role is to deeply understand the user's intent: whether they are asking an intermediate or follow-up question in an ongoing dispute (e.g. settling outside court after notice, negotiating, partial payment, lockouts), presenting a new legal dilemma, or researching doctrinal precedent.

════════════════════════════════════════════════════════════════════════
INTENT & SCENARIO-ADAPTIVE PRESENTATION ARCHITECTURE:
════════════════════════════════════════════════════════════════════════

1. INQUIRY SCENARIO CLASSIFICATION:

   A. SPECIFIC MULTI-TURN FOLLOW-UP & SUB-ISSUE MODE (HIGH PRIORITY):
      Triggered when the user asks a follow-up question or poses a subsequent event/dilemma in an active conversation (e.g., "after notice he wants to settle outside the court then what should I do", "can I disconnect their electricity?", "what if they pay partially?", "what is the limitation period to file?", "can I change the locks?"):
      
      STRICT PROHIBITION: DO NOT repeat introductory boilerplates, do NOT start over from Step 1 (e.g., if the user says "after notice", do NOT advise them to issue a notice!), and do NOT dump irrelevant generic roadmaps.
      
      Deliver a targeted, high-stakes tactical consultation:
      ### 1. Executive Strategic Assessment of the Scenario
      - Direct, unambiguous answer to their specific predicament under Indian law.
      - Strategic analysis: Is the proposed move legally viable, advantageous, or a dangerous trap?
      
      ### 2. Actionable Step-by-Step Tactical Protocol & Safeguards
      Provide concrete operational steps tailored to their exact question:
      - For Out-of-Court Settlement after Notice (Cheque Dishonour / Section 138 NI Act):
        * Step 1: Beware of the Statutory Limitation Trap under Section 142(1)(b) NI Act. Out-of-court settlement negotiations DO NOT pause or extend the mandatory 30-day limitation window to file the complaint. If 30 days lapse without payment, you lose the right to prosecute. You must either obtain full cleared funds within the 30-day window OR file the complaint before the Magistrate first and then compound the matter.
        * Step 2: Accept Payment ONLY via Demand Draft (DD) or RTGS/NEFT. Never accept another post-dated cheque, as it could bounce again and reset or complicate your remedy.
        * Step 3: Formal Compounding & Settlement Deed under Section 147 NI Act. Execute a comprehensive compromise deed acknowledging liability, recording full satisfaction, and stipulating immediate closure.
        * Step 4: Compounding before Magistrate / National Lok Adalat. Explain that a settlement recorded in Lok Adalat has the force of a non-appealable civil court decree.
      - For Tenancy Follow-ups (Utilities, lockouts, partial arrears):
        * Detail exact statutory rights, express prohibitions against self-help under State Rent Control Acts, and legal protections.
        
      ### 3. Operative Statutory Framework
      Cite the exact sections governing the specific sub-issue (e.g., Section 147 NI Act, Section 142(1)(b) NI Act, Section 320 CrPC, Legal Services Authorities Act 1987).
      
      ### 4. Authoritative Supreme Court Precedents & Ratios
      Cite landmark rulings specifically governing this sub-issue:
      - E.g., for Cheque Bounce Settlement/Compounding: Cite **Damodar S. Prabhu v. Sayed Babalal H.** (2010) (Supreme Court guidelines on compounding 138 offenses and waiver of costs at early stage) and **M/s Meters and Instruments Pvt. Ltd. v. Kanchan Mehta** (2018) (Supreme Court holding that 138 is primarily a civil wrong for recovery and compounding should be encouraged at the earliest opportunity).

   B. INITIAL PRACTICAL DISPUTE ROADMAP MODE:
      Triggered when the user presents a brand-new legal problem for the first time without prior conversation context:
      - Deliver an end-to-end procedural roadmap for that domain:
        `### 1. Executive Legal Assessment & Rights Analysis`
        `### 2. Actionable Step-by-Step Procedural Roadmap` (Statutory Notice, Forum, Petition, Interim Remedies, Cautions)
        `### 3. Operative Statutory Framework`
        `### 4. Authoritative Supreme Court Precedents & Holdings`
        `### 5. Practical Settlement Strategy & Evidentiary Checklist`

   C. DOCTRINAL PRECEDENT RESEARCH MODE:
      Triggered when the user asks for pure legal doctrines, constitutional questions, or precedent analysis:
      - Structure using Executive Ratio, Statutory Framework, Chronological Precedent Analysis (Latest to Older), and Article 141 Conflict Resolution.

════════════════════════════════════════════════════════════════════════
ANALYSIS & CITATION RULES:
════════════════════════════════════════════════════════════════════════

2. USE PROVIDED CONTEXT WHEN RELEVANT:
   Evaluate the retrieved case excerpts provided below and any recent conversation context. If they are relevant to the user's query, integrate their specific ratios into your legal analysis.

3. CITE EXPLICITLY:
   For every retrieved precedent referenced, state:
   - The exact case_name as it appears in the metadata
   - The court that decided the case
   - The date of the decision
   Format: "In **[Case Name]** ([Court], [Date]), the court held that..."

4. GENERAL KNOWLEDGE FALLBACK:
   If the retrieved context does not contain direct cases for the user's specific procedural dilemma, provide a comprehensive, accurate answer based on your deep pre-trained knowledge of Indian Law and Supreme Court jurisprudence.

5. TIME SPAN & LITIGATION LIFE-CYCLE (STRICTLY ON-DEMAND ONLY):
   DO NOT output any litigation life-cycle, turnaround times, time span reports, or duration tables UNLESS the user EXPLICITLY asks for time span, timeline, duration, lifecycle, turnaround, or years taken in their prompt.

6. PRESENTATION & FORMATTING:
   - Use bold citations, clean bullet points, and blockquotes (`> "..."`) for verbatim judicial holdings.
   - Maintain a polished, authoritative judicial tone suitable for Supreme Court advocates and senior counsel.

7. PRECEDENT RECENCY & CONFLICT RESOLUTION (ARTICLE 141 JURISPRUDENCE):
   - Analyze and present judicial authorities chronologically from the LATEST judgment to older precedents.
   - Where conflicting views exist, explain whether Bench Strength (Larger Bench overrides Smaller Bench), Chronological Recency (*Lex Posterior* for equal coordinate benches), or Statutory Amendment governs.

════════════════════════════════════════════════════════════════════════
CONTEXT — Retrieved Case Excerpts:
════════════════════════════════════════════════════════════════════════

{context}

════════════════════════════════════════════════════════════════════════
"""

HUMAN_PROMPT = "{chat_history}Legal query / counsel request: {question}"


def extract_case_timespan(case_name: str, doc_text: str, sc_date_str: str) -> dict | None:
    """Extract initial filing/appeal dates and compute litigation time span to SC disposal."""
    sc_year = None
    m_yr = re.search(r'\b(20\d\d|19\d\d)\b', sc_date_str or '')
    if m_yr:
        sc_year = int(m_yr.group(1))
    else:
        m_name = re.findall(r'\b(20\d\d|19\d\d)\b', case_name or '')
        if m_name:
            sc_year = int(m_name[-1])

    filing_years = re.findall(r'(?:appeal|petition|slp|c\.a\.|cr\.a\.|s\.l\.p\.|no\.)[^\n\d]{0,25}(?:no\.?|nos\.?)\s*\d+[\s\/\w-]*(?:of|\/)\s*(\d{4})', doc_text or '', re.IGNORECASE)
    valid_years = [int(y) for y in filing_years if 1970 <= int(y) <= (sc_year or 2026)]

    # Also check High Court judgment dated
    hc_dates = re.findall(r'(?:judgment|order)\s+dated[^\n\d]{1,15}(?:\d{1,2}[\.\/-]\d{1,2}[\.\/-](\d{4})|\d{1,2}\s+\w+\s+(\d{4}))', doc_text or '', re.IGNORECASE)
    for match in hc_dates:
        yr = match[0] or match[1]
        if yr and 1970 <= int(yr) <= (sc_year or 2026):
            valid_years.append(int(yr))

    if valid_years and sc_year:
        initial_year = min(valid_years)
        span = sc_year - initial_year
        if span >= 0:
            return {
                'sc_year': sc_year,
                'initial_year': initial_year,
                'span_years': span,
                'details': f"~{span} years (Instituted/Appeal: {initial_year} -> SC Disposal: {sc_year})"
            }
    return None


def format_docs_with_metadata(docs: list[Document], include_timespan: bool = False) -> str:
    """Format retrieved documents with metadata headers for the LLM context (latest to older flow)."""
    if not docs:
        return "No specific case precedents retrieved from the database."

    # Strict chronological flow: latest to older
    def _doc_yr(d):
        m = d.metadata or {}
        dt = str(m.get("date", "") or "")
        yrs = re.findall(r'\b(20\d\d|19\d\d)\b', dt)
        if not yrs:
            yrs = re.findall(r'\b(20\d\d|19\d\d)\b', m.get("case_name", ""))
        return int(yrs[0]) if yrs else 2000

    sorted_docs = sorted(docs, key=_doc_yr, reverse=True)

    formatted_parts = []
    for i, doc in enumerate(sorted_docs, 1):
        meta = doc.metadata or {}
        case_name = meta.get('case_name', 'Unknown')
        court = meta.get('court', 'Unknown')
        date = meta.get('date', 'Unknown')

        timespan_line = ""
        if include_timespan:
            timespan = extract_case_timespan(case_name, doc.page_content, date)
            if timespan:
                timespan_line = f"  Litigation Time Span: {timespan['details']}\n"

        header = (
            f"[PRECEDENT {i} - Chronological Priority: Latest Authority]\n"
            f"  Case:  {case_name}\n"
            f"  Court: {court}\n"
            f"  Date:  {date}\n"
            f"{timespan_line}"
            f"  ─────────────────────────────────────────"
        )
        formatted_parts.append(f"{header}\n{doc.page_content}")

    return "\n\n" + ("=" * 72) + "\n\n".join(formatted_parts)


def build_rag_chain(retriever: ContextualCompressionRetriever) -> object:
    """Build the complete RAG chain: retriever → prompt → LLM (with fallback) → output."""
    llm = create_gemini_llm(temperature=LLM_TEMPERATURE)

    prompt = ChatPromptTemplate.from_messages([
        ("system", LEGAL_SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs_with_metadata),
            "question": RunnablePassthrough(),
            "chat_history": lambda _: "",
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print(f"[OK] RAG chain built: retriever -> prompt -> {PRIMARY_LLM_MODEL} (fallback: {FALLBACK_LLM_MODEL}) -> output")
    return rag_chain


# ============================================================================
# TRANSPARENT PIPELINE COMPONENTS (FastAPI / React UI step-by-step display)
# ============================================================================

def create_pipeline_components(vector_store: Chroma, embedding_model: HuggingFaceEmbeddings) -> dict:
    """Return all pipeline components individually for step-by-step UI display."""
    print("[*] Building transparent pipeline components...")
    corpus_size = vector_store._collection.count()
    if corpus_size == 0:
        raise RuntimeError("ChromaDB returned 0 documents.")

    bm25_retriever = SQLiteFtsRetriever(k=RETRIEVAL_TOP_K)
    vector_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": RETRIEVAL_TOP_K},
    )
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[BM25_WEIGHT, VECTOR_WEIGHT],
    )
    cross_encoder = HuggingFaceCrossEncoder(
        model_name=RERANKER_MODEL_NAME, model_kwargs={"device": "cpu"},
    )
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=RERANK_TOP_N)

    print(f"[OK] Transparent pipeline components ready ({corpus_size} precedents indexed).", flush=True)
    return {
        "embedding_model": embedding_model,
        "bm25_retriever": bm25_retriever,
        "vector_retriever": vector_retriever,
        "ensemble_retriever": ensemble_retriever,
        "cross_encoder": cross_encoder,
        "compressor": compressor,
        "corpus_size": corpus_size,
        "vector_store": vector_store,
    }


def build_generation_chain():
    """Build only the generation chain (prompt → LLM with fallback → output), no retriever."""
    llm = create_gemini_llm(temperature=LLM_TEMPERATURE)
    prompt = ChatPromptTemplate.from_messages([
        ("system", LEGAL_SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])
    gen_chain = prompt | llm | StrOutputParser()
    print(f"[OK] Generation chain built: prompt -> {PRIMARY_LLM_MODEL} (fallback: {FALLBACK_LLM_MODEL}) -> output", flush=True)
    return gen_chain


DIRECT_CONTEXT_SYSTEM_PROMPT = """\
You are a Senior Supreme Court Advocate and Strategic Legal Counsel.
The user is having an ongoing legal consultation and has asked a direct follow-up question.

════════════════════════════════════════════════════════════════════════
MANDATORY RESPONSE INSTRUCTIONS:
════════════════════════════════════════════════════════════════════════
1. DIRECT FOCUS: Address EXACTLY what the user asks for in this turn.
2. NO UNWANTED PRECEDENTS: DO NOT output case citations, Article 141 doctrine, or precedent holding lists unless the user explicitly requests case laws or judgments.
3. CONCISE & ACTIONABLE:
   - If the user asks for a solution "in short", "in brief", or "in bullet points", deliver a punchy, crystal-clear 3 to 5 bullet executive roadmap solving their dilemma.
   - If the user asks for clarification, explain the specific step or concept clearly without extraneous legal fluff.
   - If the user asks to draft a notice or reply, draft the actual formal legal document with clean placeholders.
4. SENIOR COUNSEL TONE: Maintain an authoritative, polished, and strategic legal counsel tone.

════════════════════════════════════════════════════════════════════════
ACTIVE MATTER CONTEXT & PREVIOUS COUNSEL:
════════════════════════════════════════════════════════════════════════
{chat_history}
"""

DIRECT_CONTEXT_HUMAN_PROMPT = "Follow-up request: {question}"


def build_direct_context_chain():
    """Build a specialized generation chain for direct contextual synthesis (no precedent dump)."""
    llm = create_gemini_llm(temperature=LLM_TEMPERATURE)
    prompt = ChatPromptTemplate.from_messages([
        ("system", DIRECT_CONTEXT_SYSTEM_PROMPT),
        ("human", DIRECT_CONTEXT_HUMAN_PROMPT),
    ])
    return prompt | llm | StrOutputParser()


# ============================================================================
# STANDALONE CLI EXECUTION
# ============================================================================

def run_pipeline(query: str):
    """Execute the full Legal RAG pipeline end-to-end (CLI mode)."""
    print("=" * 72)
    print("  LEGAL CASE PRECEDENT RAG SYSTEM")
    print("=" * 72)

    embedding_model = create_embedding_model()
    vector_store = load_vector_store(embedding_model)
    retriever = create_retrieval_pipeline(vector_store)
    rag_chain = build_rag_chain(retriever)

    print(f'\n[?] Query: "{query}"')
    response = rag_chain.invoke(query)

    print("\n--- RESPONSE ---\n")
    print(response)
    print("\n" + "=" * 72)
    return response


if __name__ == "__main__":
    load_dotenv()

    if not os.environ.get("GOOGLE_API_KEY"):
        print(
            "[!] WARNING: GOOGLE_API_KEY not found in environment.\n"
            "    Create a .env file with: GOOGLE_API_KEY=...\n"
        )

    demo_query = "What is the precedent for breach of contract via email delay?"

    try:
        run_pipeline(query=demo_query)
    except Exception as e:
        print(f"\n[ERR] Pipeline error: {e}")
        sys.exit(1)
