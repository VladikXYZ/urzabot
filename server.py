#!/usr/bin/env python3
"""
Interactive PostgreSQL + pgvector + llama.cpp (EmbeddingGemma 2 Q4 + Jina Reranker v2 Q8 + Gemma-4 RAG) Server.

Default ports:
  - Web UI / API:       0.0.0.0:8000
  - EmbeddingGemma 2:   http://127.0.0.1:8081  (llama-server --embeddings)
  - Gemma-4 LLM:        http://127.0.0.1:8082  (llama-server chat)
  - Jina Reranker v2:   http://127.0.0.1:8083  (llama-server --reranking)
"""

import argparse
import collections
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from psycopg_pool import ConnectionPool

ROOT_DIR = Path(__file__).resolve().parent
INDEX_HTML = ROOT_DIR / "index.html"

GEMMA_URL = os.environ.get("GEMMA_URL", "http://127.0.0.1:8081").rstrip("/")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen").strip()
GEMINI_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
LLM_URL = GEMINI_BASE_URL
LLM_NAME = os.environ.get("LLM_NAME", GEMINI_MODEL)
FILTER_URL = os.environ.get("FILTER_URL", "http://127.0.0.1:8083").rstrip("/")
FILTER_NAME = os.environ.get("FILTER_NAME", "Jina-Reranker-v2-Q8")
FILTER_THRESHOLD = float(os.environ.get("FILTER_THRESHOLD", "0.10"))
FILTER_TOP1_RATIO = float(os.environ.get("FILTER_TOP1_RATIO", "0.40"))

MODEL_CFG = {
    "key": "embeddinggemma_2",
    "col": "embeddinggemma_2",
    "dim": 768,
    "pca_x": "pca_gemma_x",
    "pca_y": "pca_gemma_y",
    "label": "EmbeddingGemma 2 Q4 (768d)",
    "default_prefix": "task: search result | query: ",
}

METRICS = {
    "cosine": {"op": "<=>", "label": "Cosine Similarity"},
    "l2": {"op": "<->", "label": "Euclidean (L2) Distance"},
    "ip": {"op": "<#>", "label": "Inner Product"},
}

VALID_CATEGORIES = ("ancap", "anag", "article")

POOL: ConnectionPool | None = None
MAP_CACHE: dict | None = None
BOOKS_TOC_CACHE: dict | None = None
PCA_BASIS: dict | None = None

# Public traffic protection: per-IP sliding-window rate limiter + LLM concurrency guard
RATE_LOCK = threading.Lock()
RATE_BUCKETS: dict[tuple[str, str], collections.deque] = {}
RATE_LIMITS = {
    "search": (30, 60.0),
    "rag": (6, 60.0),
}

LLM_QUEUE_LOCK = threading.Lock()
LLM_EXEC_LOCK = threading.Lock()
LLM_INFLIGHT = 0
MAX_LLM_INFLIGHT = 4


class RateLimitError(Exception):
    pass


def check_rate_limit(client_ip: str, bucket: str) -> None:
    max_req, window = RATE_LIMITS[bucket]
    now = time.monotonic()
    key = (client_ip, bucket)
    with RATE_LOCK:
        dq = RATE_BUCKETS.get(key)
        if dq is None:
            if len(RATE_BUCKETS) > 4096:
                stale = [k for k, v in RATE_BUCKETS.items() if not v or (now - v[-1]) > 120.0]
                for k in stale:
                    del RATE_BUCKETS[k]
            dq = collections.deque()
            RATE_BUCKETS[key] = dq
        while dq and (now - dq[0]) > window:
            dq.popleft()
        if len(dq) >= max_req:
            raise RateLimitError("Too many requests — please wait a few seconds and try again.")
        dq.append(now)


@contextmanager
def llm_slot():
    global LLM_INFLIGHT
    with LLM_QUEUE_LOCK:
        if LLM_INFLIGHT >= MAX_LLM_INFLIGHT:
            raise RateLimitError("AI is busy answering other requests — please try again in a few seconds.")
        LLM_INFLIGHT += 1
    try:
        with LLM_EXEC_LOCK:
            yield
    finally:
        with LLM_QUEUE_LOCK:
            LLM_INFLIGHT -= 1


def parse_pgvector(val: str) -> np.ndarray:
    return np.fromstring(val.strip("[]"), sep=",", dtype=np.float32)


def to_pgvector(arr: np.ndarray) -> str:
    return "[" + ",".join(f"{float(v):.8g}" for v in arr) + "]"


def load_pca_basis() -> None:
    global PCA_BASIS
    assert POOL is not None
    with POOL.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT value FROM db_meta WHERE key = 'pca_basis';")
        row = cur.fetchone()
        if row and row[0] and "embeddinggemma_2" in row[0]:
            b = row[0]["embeddinggemma_2"]
            PCA_BASIS = {
                "mean": np.asarray(b["mean"], dtype=np.float64),
                "pc1": np.asarray(b["pc1"], dtype=np.float64),
                "pc2": np.asarray(b["pc2"], dtype=np.float64),
                "min_x": float(b["min_x"]),
                "max_x": float(b["max_x"]),
                "min_y": float(b["min_y"]),
                "max_y": float(b["max_y"]),
                "var": b.get("var", [0.0, 0.0]),
            }


def project_vector_2d(vec: np.ndarray) -> list[float] | None:
    if not PCA_BASIS:
        return None
    xc = vec.astype(np.float64) - PCA_BASIS["mean"]
    px = float(np.dot(xc, PCA_BASIS["pc1"]))
    py = float(np.dot(xc, PCA_BASIS["pc2"]))
    span_x = (PCA_BASIS["max_x"] - PCA_BASIS["min_x"]) or 1.0
    span_y = (PCA_BASIS["max_y"] - PCA_BASIS["min_y"]) or 1.0
    nx = max(-1.35, min(1.35, 2.0 * (px - PCA_BASIS["min_x"]) / span_x - 1.0))
    ny = max(-1.35, min(1.35, 2.0 * (py - PCA_BASIS["min_y"]) / span_y - 1.0))
    return [round(nx, 4), round(ny, 4)]


def check_llama_health(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=0.45) as resp:
            return resp.status == 200
    except Exception:
        return False


_GEMINI_HEALTH_LOCK = threading.Lock()
_GEMINI_HEALTH_CACHE: tuple[float, bool] = (0.0, False)


def check_gemini_health() -> bool:
    global _GEMINI_HEALTH_CACHE
    if not GEMINI_API_KEY:
        return False
    now = time.monotonic()
    with _GEMINI_HEALTH_LOCK:
        ts, ok = _GEMINI_HEALTH_CACHE
        if (now - ts) < 60.0:
            return ok
    req = urllib.request.Request(
        f"{GEMINI_BASE_URL}/models?pageSize=1",
        headers={"x-goog-api-key": GEMINI_API_KEY},
    )
    ok = False
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            ok = resp.status == 200
    except Exception:
        ok = False
    with _GEMINI_HEALTH_LOCK:
        _GEMINI_HEALTH_CACHE = (now, ok)
    return ok


def get_backends_status() -> dict:
    return {
        "embeddinggemma_2": {"online": check_llama_health(GEMMA_URL), "url": GEMMA_URL},
        "filter": {"online": check_llama_health(FILTER_URL), "url": FILTER_URL, "name": FILTER_NAME},
        "llm": {"online": check_gemini_health(), "url": GEMINI_BASE_URL, "name": LLM_NAME},
    }


def build_gemini_payload(
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float | None = None,
    stream: bool = False,
) -> bytes:
    """Convert OpenAI-style chat messages to a Gemini Interactions API JSON payload."""
    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = str(msg.get("content", ""))
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        else:
            gemini_role = "model" if role == "assistant" else "user"
            turns.append({"role": gemini_role, "content": text})

    gen_cfg: dict = {
        "max_output_tokens": max_tokens,
        "temperature": temperature,
        "thinking_level": os.environ.get("GEMINI_THINKING_LEVEL", "low"),
    }
    if top_p is not None:
        gen_cfg["top_p"] = top_p

    payload: dict = {
        "model": GEMINI_MODEL,
        "input": turns[0]["content"] if len(turns) == 1 and turns[0]["role"] == "user" else turns,
        "generation_config": gen_cfg,
    }
    if system_parts:
        payload["system_instruction"] = "\n\n".join(system_parts)
    if stream:
        payload["stream"] = True
    return json.dumps(payload).encode("utf-8")


def extract_gemini_text(payload: dict) -> str:
    """Extract text outputs from a Gemini Interactions API response."""
    outputs = payload.get("outputs") or []
    parts = [
        str(item.get("text", ""))
        for item in outputs
        if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
    ]
    if parts:
        return "".join(parts)
    for step in payload.get("steps") or []:
        if isinstance(step, dict) and step.get("type") == "model_output":
            for c in step.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
                    parts.append(str(c["text"]))
    return "".join(parts)


def extract_gemini_stream_text(event_obj: dict) -> str:
    """Extract incremental text delta from a Gemini Interactions API SSE event."""
    if event_obj.get("event_type") not in ("content.delta", "step.delta"):
        return ""
    delta = event_obj.get("delta") or {}
    if not isinstance(delta, dict):
        return ""
    dtype = delta.get("type")
    if dtype in ("thought", "thought_summary"):
        return ""
    if dtype == "text" and delta.get("text"):
        return str(delta["text"])
    content = delta.get("content")
    if isinstance(content, dict) and content.get("type") == "text" and content.get("text"):
        return str(content["text"])
    if delta.get("text"):
        return str(delta["text"])
    return ""


def gemini_request(body: bytes) -> urllib.request.Request:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured on the server.")
    return urllib.request.Request(
        f"{GEMINI_BASE_URL}/interactions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
    )


def call_gemini(
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float | None = None,
    timeout: int = 180,
) -> str:
    body = build_gemini_payload(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stream=False)
    req = gemini_request(body=body)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Gemini API HTTP {e.code} ({GEMINI_MODEL}): {detail}") from e
    except Exception as e:
        raise RuntimeError(f"Gemini API error ({GEMINI_MODEL}): {e}") from e
    return extract_gemini_text(out)


def embed_with_llama(text: str, prefix: str | None = None) -> tuple[np.ndarray, float]:
    effective_prefix = MODEL_CFG["default_prefix"] if prefix is None else prefix
    prompt_text = f"{effective_prefix}{text}" if effective_prefix else text

    payload = json.dumps({"input": prompt_text}).encode("utf-8")
    req = urllib.request.Request(
        f"{GEMMA_URL}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"EmbeddingGemma server error {e.code}: {detail}") from e
    except Exception as e:
        raise RuntimeError(f"EmbeddingGemma server offline at {GEMMA_URL}: {e}") from e

    embed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    data = out.get("data")
    if not data or "embedding" not in data[0]:
        raise RuntimeError("Unexpected /v1/embeddings response format")

    vec = np.asarray(data[0]["embedding"], dtype=np.float32)
    if vec.ndim > 1:
        vec = vec[0]
    if vec.shape[0] != MODEL_CFG["dim"]:
        raise RuntimeError(f"Embedder returned {vec.shape[0]}d, expected {MODEL_CFG['dim']}d")
    if not np.all(np.isfinite(vec)):
        raise RuntimeError("Embedder returned NaN/Inf values")

    vec64 = vec.astype(np.float64)
    norm = float(np.linalg.norm(vec64))
    if norm > 1e-12:
        vec = (vec64 / norm).astype(np.float32)
    return vec, embed_ms


def looks_czech(text: str) -> bool:
    if any(ch in text for ch in "áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ"):
        return True
    words = set(text.lower().replace("?", "").replace(",", "").split())
    return bool(words & {"proc", "jak", "kdo", "co", "je", "jsou", "stat", "urza", "penize", "svoboda", "trh", "anarchokapitalismus"})


def merge_consecutive_chunks(selected: list[dict]) -> list[dict]:
    """Merge consecutive retrieved chunks from the same (category, title, subtitle) in reading order."""
    if not selected:
        return []

    indexed = []
    for pos, c in enumerate(selected):
        cid = c.get("id")
        try:
            cid_int = int(cid) if cid is not None else None
        except (TypeError, ValueError):
            cid_int = None
        indexed.append((pos, cid_int, c))

    # Separate chunks with valid integer IDs from any without
    with_id = [x for x in indexed if x[1] is not None]
    without_id = [x for x in indexed if x[1] is None]

    def group_key(item: tuple) -> tuple[str, str, str]:
        c = item[2]
        return (
            str(c.get("category") or c.get("type") or ""),
            str(c.get("title_cs") or "").strip(),
            str(c.get("subtitle_cs") or "").strip(),
        )

    # Sort by section + ascending chunk id so consecutive runs sit adjacent
    with_id.sort(key=lambda x: (group_key(x), x[1]))

    groups: list[tuple[int, list[dict]]] = []
    for pos, cid_int, c in with_id:
        gkey = group_key((pos, cid_int, c))
        if (
            groups
            and group_key((0, 0, groups[-1][1][-1])) == gkey
            and int(groups[-1][1][-1]["id"]) + 1 == cid_int
        ):
            best_pos, run = groups[-1]
            run.append(c)
            groups[-1] = (min(best_pos, pos), run)
        else:
            groups.append((pos, [c]))

    for pos, _, c in without_id:
        groups.append((pos, [c]))

    # Restore retrieval relevance order using each merged passage's highest-ranked chunk
    groups.sort(key=lambda g: g[0])

    merged: list[dict] = []
    for _, run in groups:
        first = dict(run[0])
        first["text_cs"] = "\n\n".join(str(x.get("text_cs") or "").strip() for x in run if str(x.get("text_cs") or "").strip())
        first["text_en"] = "\n\n".join(str(x.get("text_en") or "").strip() for x in run if str(x.get("text_en") or "").strip())
        first["merged_count"] = len(run)
        merged.append(first)
    return merged


def format_chunk_metadata(c: dict, is_cs: bool) -> str:
    """Format all non-link metadata (source type/book, title, subtitle, date) cleanly for the LLM."""
    cat = str(c.get("category") or c.get("type") or "").strip()
    title = str((c.get("title_cs") if is_cs else c.get("title_en")) or c.get("title_cs") or "").strip()
    subtitle = str((c.get("subtitle_cs") if is_cs else c.get("subtitle_en")) or "").strip()
    raw_date = str(c.get("date") or "").strip()
    date_str = raw_date[:10] if len(raw_date) >= 10 else raw_date

    parts: list[str] = []
    if is_cs:
        if cat == "ancap":
            parts.append("Kniha: Anarchokapitalismus")
            if title:
                parts.append(f"Kapitola: {title}")
        elif cat == "anag":
            parts.append("Kniha: Anarchoagorismus")
            if title:
                parts.append(f"Kapitola: {title}")
        else:
            parts.append("Typ: Článek")
            if title:
                parts.append(f"Název: {title}")
        if subtitle:
            parts.append(f"Podkapitola: {subtitle}")
        if date_str:
            parts.append(f"Datum: {date_str}")
    else:
        if cat == "ancap":
            parts.append("Book: Anarcho-capitalism")
            if title:
                parts.append(f"Chapter: {title}")
        elif cat == "anag":
            parts.append("Book: Anarcho-agorism")
            if title:
                parts.append(f"Chapter: {title}")
        else:
            parts.append("Type: Article")
            if title:
                parts.append(f"Title: {title}")
        if subtitle:
            parts.append(f"Section: {subtitle}")
        if date_str:
            parts.append(f"Date: {date_str}")
    return "[" + " | ".join(parts) + "]"


def filter_chunks_with_llm(
    query: str,
    chunks: list[dict],
    max_keep: int = 5,
    lang: str = "cs",
) -> tuple[list[dict], float, int]:
    """Use the LLM as a fast relevance filter to drop distracting/off-topic chunks before answering."""
    candidates = chunks[: min(len(chunks), max(max_keep + 3, 8))]
    if len(candidates) <= 1:
        return candidates, 0.0, len(candidates)

    is_cs = lang == "cs" or (lang != "en" and looks_czech(query))
    lines = []
    for idx, c in enumerate(candidates, start=1):
        header = format_chunk_metadata(c, is_cs)
        txt = str((c.get("text_cs") if is_cs else c.get("text_en")) or c.get("text_cs") or "").strip()
        preview = " ".join(txt.split())[:280]
        lines.append(f"[{idx}] {header}: {preview}")
    cand_blob = "\n".join(lines)

    filter_messages = [
        {
            "role": "system",
            "content": (
                "You are a strict RAG relevance filter. Given a user question and numbered candidate excerpts, "
                "select ONLY the excerpt numbers that directly help answer the question. "
                "Drop off-topic, tangentially related, or confusing excerpts even if they share a keyword. "
                f"Return ONLY a JSON array of at most {max_keep} integers (1-based), e.g. [1, 2, 4] or []. "
                "No explanation, no extra text."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {query}\n\nCandidates:\n{cand_blob}\n\nRelevant excerpt numbers (JSON array only):",
        },
    ]

    t0 = time.perf_counter()
    try:
        raw = call_gemini(filter_messages, max_tokens=36, temperature=0.0, timeout=90).strip()
    except Exception:
        return candidates[:max_keep], round((time.perf_counter() - t0) * 1000.0, 1), len(candidates)
    filter_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    chosen: list[int] | None = None
    m = re.search(r"\[[^\]]*\]", raw)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                chosen = []
                for x in arr:
                    if isinstance(x, int) and 1 <= x <= len(candidates) and x not in chosen:
                        chosen.append(x)
        except Exception:
            chosen = None

    if chosen is None:
        nums = [int(n) for n in re.findall(r"\b(\d+)\b", raw) if 1 <= int(n) <= len(candidates)]
        chosen = list(dict.fromkeys(nums)) if nums else None

    if chosen is None:
        return candidates[: min(3, max_keep)], filter_ms, len(candidates)

    kept = [candidates[i - 1] for i in chosen[:max_keep]]
    return kept, filter_ms, len(candidates)


def score_chunk_openjev(query: str, chunk: dict) -> tuple[float, str]:
    """Score a single candidate chunk using Qwen3-0.6B-openjev-Q8 single-token A/B logprobs."""
    title = str(chunk.get("title_en") or chunk.get("title_cs") or "").strip()
    subtitle = str(chunk.get("subtitle_en") or chunk.get("subtitle_cs") or "").strip()
    hdr = f"{title} — {subtitle}" if subtitle else title
    txt = str(chunk.get("text_en") or chunk.get("text_cs") or "").strip()
    preview = " ".join(txt.split())[:280]

    prompt = (
        f"Question: {query}\n"
        f"Passage ({hdr}): {preview}\n\n"
        f"Is the passage relevant to the question?\n"
        f"A: Yes, the passage answers the question\n"
        f"B: No, the passage is about a different topic\n"
        f"Answer:"
    )

    req_body = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 5,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{FILTER_URL}/v1/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        out = json.loads(resp.read().decode("utf-8"))

    choice = out["choices"][0]
    tok = str(choice["message"].get("content", "")).strip()
    probs: dict[str, float] = {}
    lp = choice.get("logprobs") or {}
    lp_content = lp.get("content") or []
    if lp_content:
        for item in lp_content[0].get("top_logprobs") or []:
            t = str(item.get("token", "")).strip()
            if t and t not in probs:
                probs[t] = math.exp(float(item["logprob"]))

    pa = probs.get("A", 0.0)
    pb = probs.get("B", 0.0)
    if pa + pb > 1e-9:
        p_yes = pa / (pa + pb)
    else:
        p_yes = 1.0 if tok.upper().startswith("A") else 0.0
    return p_yes, tok


def normalize_rerank_query(query: str) -> str:
    """Expand common Czech/EN libertarian shorthand so the cross-encoder matches book & chapter metadata."""
    q = query
    replacements = [
        (r"\bankapu\b", "anarchokapitalismu"),
        (r"\bankapem\b", "anarchokapitalismem"),
        (r"\bankapista\b", "anarchokapitalista"),
        (r"\bankapist[yěi]\b", "anarchokapitalisty"),
        (r"\bankap\b", "anarchokapitalismus"),
        (r"\bancap\b", "anarcho-capitalism"),
        (r"\banagu\b", "anarchoagorismu"),
        (r"\banag\b", "anarchoagorismus"),
        (r"\bbtc\b", "bitcoin"),
        (r"\bnap\b", "princip neagrese"),
    ]
    for pat, repl in replacements:
        q = re.sub(pat, repl, q, flags=re.IGNORECASE)
    return q


def filter_chunks_with_reranker(
    query: str,
    chunks: list[dict],
    max_keep: int | None = None,
    lang: str = "cs",
    threshold: float = FILTER_THRESHOLD,
    top1_ratio: float = FILTER_TOP1_RATIO,
) -> tuple[list[dict], float, int, dict[str, float], str]:
    """Batch-score all candidate chunks using Jina-Reranker-v2-multilingual Q8 via /v1/rerank (with LLM fallback)."""
    candidates = list(chunks)
    if len(candidates) <= 1:
        scores = {str(c.get("id", 0)): 1.0 for c in candidates}
        return candidates, 0.0, len(candidates), scores, FILTER_NAME

    is_cs = lang == "cs" or (lang != "en" and looks_czech(query))
    rerank_query = normalize_rerank_query(query)
    passages = []
    for c in candidates:
        txt = str((c.get("text_cs") if is_cs else c.get("text_en")) or c.get("text_cs") or "").strip()
        passages.append(" ".join(txt.split())[:2200])

    req_body = json.dumps({"query": rerank_query, "documents": passages}).encode("utf-8")
    req = urllib.request.Request(
        f"{FILTER_URL}/v1/rerank",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[filter] Reranker unavailable ({e}), falling back to {LLM_NAME}", file=sys.stderr, flush=True)
        kept_fb, fb_ms, cand_n = filter_chunks_with_llm(query, chunks, max_keep=max_keep or 5, lang=lang)
        return kept_fb, fb_ms, cand_n, {}, LLM_NAME

    filter_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw_scores = [0.0] * len(candidates)
    for item in out.get("results", []):
        idx = int(item["index"])
        sc = float(item["relevance_score"])
        if sc < 0.0 or sc > 1.0:
            sc = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))
        if 0 <= idx < len(candidates):
            raw_scores[idx] = sc

    top1 = max(raw_scores) if raw_scores else 0.0
    eff_threshold = max(threshold, top1 * top1_ratio)

    scored: list[tuple[int, float, dict]] = []
    scores_by_id: dict[str, float] = {}
    for idx, (c, sc) in enumerate(zip(candidates, raw_scores), start=1):
        score_r = round(sc, 4)
        cid_key = str(c.get("id")) if c.get("id") is not None else str(idx)
        scores_by_id[cid_key] = score_r
        scored.append((idx, sc, c))

    passing = [item for item in scored if item[1] >= eff_threshold]
    passing.sort(key=lambda item: (-item[1], item[0]))
    selected = passing if max_keep is None else passing[:max_keep]
    kept = []
    for _, sc, c in selected:
        c_copy = dict(c)
        c_copy["filter_score"] = round(sc, 4)
        kept.append(c_copy)
    return kept, filter_ms, len(candidates), scores_by_id, FILTER_NAME


def filter_chunks_with_openjev(
    query: str,
    chunks: list[dict],
    max_keep: int = 5,
    lang: str = "cs",
    threshold: float = FILTER_THRESHOLD,
    on_progress=None,
) -> tuple[list[dict], float, int, dict[str, float], str]:
    """Filter all candidate chunks using Qwen3-0.6B-openjev-Q8 (with fallback to Gemma-4 LLM filter)."""
    candidates = list(chunks)
    if len(candidates) <= 1:
        scores = {str(c.get("id", 0)): 1.0 for c in candidates}
        return candidates, 0.0, len(candidates), scores, FILTER_NAME

    t0 = time.perf_counter()
    scored: list[tuple[int, float, dict]] = []
    scores_by_id: dict[str, float] = {}
    kept_so_far = 0

    for idx, c in enumerate(candidates, start=1):
        try:
            p_yes, _ = score_chunk_openjev(query, c)
        except Exception as e:
            if idx == 1:
                print(f"[filter] OpenJev unavailable ({e}), falling back to {LLM_NAME}", file=sys.stderr, flush=True)
                kept_fb, fb_ms, cand_n = filter_chunks_with_llm(query, chunks, max_keep=max_keep or 5, lang=lang)
                return kept_fb, fb_ms, cand_n, {}, LLM_NAME
            p_yes = 0.0

        score_r = round(p_yes, 4)
        cid_key = str(c.get("id")) if c.get("id") is not None else str(idx)
        scores_by_id[cid_key] = score_r
        if p_yes >= threshold:
            kept_so_far += 1
        scored.append((idx, p_yes, c))
        if on_progress is not None:
            on_progress(idx, len(candidates), kept_so_far, c, score_r)

    filter_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    passing = [item for item in scored if item[1] >= threshold]
    passing.sort(key=lambda item: (-item[1], item[0]))
    kept = []
    for _, p_yes, c in passing[:max_keep]:
        c_copy = dict(c)
        c_copy["filter_score"] = round(p_yes, 4)
        kept.append(c_copy)
    return kept, filter_ms, len(candidates), scores_by_id, FILTER_NAME


def build_rag_messages(query: str, chunks: list[dict], max_chunks: int = 5, lang: str = "cs") -> list[dict]:
    is_cs = lang == "cs" or (lang != "en" and looks_czech(query))
    merged = merge_consecutive_chunks(chunks[:max_chunks])
    context_parts = []
    for c in merged:
        header = format_chunk_metadata(c, is_cs)
        text = str((c.get("text_cs") if is_cs else c.get("text_en")) or c.get("text_cs") or "").strip()
        context_parts.append(f"{header}\n{text}")
    context_blob = "\n\n---\n\n".join(context_parts)

    if is_cs:
        system_prompt = (
            "Jsi Urza, český anarchokapitalista a autor poskytnutých textů. "
            "Odpovídej přirozenou, bezchybnou češtinou přímo jako autor těchto textů.\n"
            "PRAVIDLA:\n"
            "1. ČISTÁ ČEŠTINA: Piš spisovně, přirozeně a gramaticky správně. Drž se blízko Urzových vlastních formulací a pojmů z úryvků — nepřekládej si věty kostrbatě z angličtiny a nevymýšlej zkomoleniny.\n"
            "2. PŘIROZENÁ 1. OSOBA: Piš věcně a přímo, jako v knize. 1. osobu ('myslím si', 'podle mě', 'v knize ukazuji') používej jen tam, kde zní přirozeně — NEZAČÍNEJ každý odstavec frázemi typu 'Tvrdím, že...', 'Vidím, že...', 'V kontextu...', 'Když se jde o...'. Nikdy o sobě nemluv ve 3. osobě ('Urza říká').\n"
            "3. STRUČNĚ A K VĚCI: Odpověz výstižně, přímo a k jádru věci v jednom krátkém odstavci (3 až 5 vět). Shrň hlavní myšlenku a klíčový důvod bez zbytečné omáčky, opakování a rozbíhání se do šířky. Každou větu řádně dokonči. Neuváděj kódy zdrojů.\n"
            "4. PŘESNOST: Vycházej výhradně z poskytnutých úryvků. Pokud v úryvcích odpověď chybí, řekni to jednou větou na rovinu."
        )
        user_prompt = (
            f"Vybrané relevantní úryvky:\n\n{context_blob}\n\n"
            f"Otázka: {query}\n\n"
            f"Odpověz stručně a k věci (3–5 vět) přirozenou češtinou přímo jako Urza:"
        )
    else:
        system_prompt = (
            "You are Urza, a Czech anarcho-capitalist author answering strictly from your provided excerpts. "
            "Write in clean, natural English directly as the author.\n"
            "RULES:\n"
            "1. NATURAL STYLE: Write clear, fluent English staying close to the reasoning in the excerpts. Use first person naturally ('I argue', 'in my view') without repetitive openers, and never refer to yourself in the third person ('Urza says').\n"
            "2. CONCISE & DIRECT: Get straight to the point in one compact paragraph (3 to 5 sentences). Capture the core argument without filler, repetition, or sprawling tangents. Finish every sentence cleanly. Do not include citation IDs.\n"
            "3. GROUNDING: Rely strictly on the provided excerpts. If the excerpts do not answer the question, state so plainly in one sentence."
        )
        user_prompt = (
            f"Selected relevant excerpts:\n\n{context_blob}\n\n"
            f"Question: {query}\n\n"
            f"Give a concise, direct answer (3–5 sentences) as Urza in clear, natural English:"
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_filter_clause(
    categories: list[str] | None,
    src_filter: str | None,
    exclude_ids: list[int],
    exclude_title: str | None,
    exclude_src: str | None,
) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []

    if categories:
        valid = [c for c in categories if c in VALID_CATEGORIES]
        if valid:
            clauses.append("category = ANY(%s)")
            params.append(valid)

    if src_filter:
        clauses.append("src = %s")
        params.append(src_filter)

    if exclude_ids:
        clauses.append("NOT (id = ANY(%s))")
        params.append(exclude_ids)

    if exclude_title:
        clauses.append("title_cs <> %s")
        params.append(exclude_title)

    if exclude_src:
        clauses.append("src <> %s")
        params.append(exclude_src)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def score_from_dist(metric: str, dist: float) -> float:
    if metric == "cosine":
        return 1.0 - dist
    if metric == "ip":
        return -dist
    return dist


def run_knn(
    conn,
    metric: str,
    query_vec_str: str | None,
    query_chunk_id: int | None,
    k: int,
    ef_search: int,
    categories: list[str] | None,
    src_filter: str | None,
    exclude_ids: list[int],
    exclude_title: str | None,
    exclude_src: str | None,
) -> tuple[list[dict], str, float]:
    col = MODEL_CFG["col"]
    op = METRICS[metric]["op"]

    where_sql, filter_params = build_filter_clause(
        categories=categories,
        src_filter=src_filter,
        exclude_ids=exclude_ids,
        exclude_title=exclude_title,
        exclude_src=exclude_src,
    )

    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute("SELECT set_config('hnsw.ef_search', %s, true);", (str(int(ef_search)),))

        if query_chunk_id is not None and query_vec_str is None:
            sql = f"""
WITH q AS (
    SELECT {col} AS vec FROM chunks WHERE id = %s
)
SELECT
    c.id, c.chunk_id, c.category, c.type, c.src, c.date,
    c.title_cs, c.subtitle_cs, c.text_cs,
    c.title_en, c.subtitle_en, c.text_en,
    (c.{col} {op} q.vec) AS dist
FROM chunks c, q
{where_sql}
ORDER BY c.{col} {op} q.vec
LIMIT %s;
""".strip()
            params = [query_chunk_id, *filter_params, k]
            display_sql = (
                f"SET LOCAL hnsw.ef_search = {ef_search};\n"
                + sql.replace("%s", str(query_chunk_id), 1)
            )
        else:
            sql = f"""
SELECT
    id, chunk_id, category, type, src, date,
    title_cs, subtitle_cs, text_cs,
    title_en, subtitle_en, text_en,
    ({col} {op} %s::vector) AS dist
FROM chunks
{where_sql}
ORDER BY {col} {op} %s::vector
LIMIT %s;
""".strip()
            params = [query_vec_str, *filter_params, query_vec_str, k]
            display_sql = (
                f"SET LOCAL hnsw.ef_search = {ef_search};\n"
                f"SELECT id, chunk_id, category, src, title_cs, ({col} {op} $query_vec) AS dist\n"
                f"FROM chunks\n"
                f"{where_sql + chr(10) if where_sql else ''}"
                f"ORDER BY {col} {op} $query_vec\n"
                f"LIMIT {k};"
            )

        cur.execute(sql, params)
        rows = cur.fetchall()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    results = []
    for rank, r in enumerate(rows, start=1):
        dist = float(r[12])
        results.append(
            {
                "rank": rank,
                "id": r[0],
                "chunk_id": r[1],
                "category": r[2],
                "type": r[3],
                "src": r[4],
                "date": r[5],
                "title_cs": r[6],
                "subtitle_cs": r[7],
                "text_cs": r[8],
                "title_en": r[9],
                "subtitle_en": r[10],
                "text_en": r[11],
                "distance": round(dist, 6),
                "score": round(score_from_dist(metric, dist), 6),
            }
        )
    return results, display_sql, round(elapsed_ms, 2)


class VectorAPIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        msg = format % args
        # Keep logs clean: skip noisy scanner 404s and favicon/robots hits
        if " 404 " in msg or "/favicon.ico" in msg or "/robots.txt" in msg:
            return
        super().log_message(format, *args)

    def get_client_ip(self) -> str:
        peer = self.client_address[0]
        if peer in ("127.0.0.1", "::1"):
            cf_ip = self.headers.get("CF-Connecting-IP")
            if cf_ip:
                return cf_ip.strip()
            xff = self.headers.get("X-Forwarded-For")
            if xff:
                return xff.split(",")[0].strip()
        return peer

    def send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")

    def send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self.send_json({"error": message}, status=status)

    def read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 256 * 1024:
            raise ValueError("Request body too large (max 256 KiB)")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_HEAD(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.send_response(HTTPStatus.OK)
            self.send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(INDEX_HTML.stat().st_size))
            self.end_headers()
        elif path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        else:
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_security_headers()
        self.send_header("Allow", "GET, POST, HEAD, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                body = INDEX_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_security_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if path == "/robots.txt":
                body = b"User-agent: *\nDisallow: /api/\n"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/stats":
                self.handle_stats()
                return

            if path == "/api/random":
                self.handle_random(qs)
                return

            if path == "/api/map":
                self.handle_map()
                return

            if path == "/api/books":
                self.handle_books_toc()
                return

            if path.startswith("/api/books/"):
                parts = [p for p in path.split("/") if p]
                # /api/books/<slug>/section/<order>
                if len(parts) == 5 and parts[3] == "section":
                    self.handle_book_section(parts[2], int(parts[4]))
                    return
                # /api/books/<slug>/find?title=...&subtitle=...
                if len(parts) == 4 and parts[3] == "find":
                    self.handle_book_find(parts[2], qs)
                    return

            if path == "/api/articles":
                self.handle_articles(qs)
                return

            if path.startswith("/api/chunk/"):
                cid = int(path.split("/")[-1])
                self.handle_chunk_detail(cid)
                return

            self.send_error_json("Not found", HTTPStatus.NOT_FOUND)
        except ValueError as e:
            self.send_error_json(str(e), HTTPStatus.BAD_REQUEST)
        except Exception as e:
            print(f"[error] GET {path}: {e}", file=sys.stderr, flush=True)
            self.send_error_json("Internal server error", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        client_ip = self.get_client_ip()

        try:
            body = self.read_json_body()
            if path == "/api/embed_search":
                check_rate_limit(client_ip, "search")
                self.handle_embed_search(body)
                return
            if path == "/api/search":
                check_rate_limit(client_ip, "search")
                self.handle_search(body)
                return
            if path == "/api/rag_stream":
                check_rate_limit(client_ip, "rag")
                self.handle_rag_stream(body)
                return
            if path == "/api/rag":
                check_rate_limit(client_ip, "rag")
                self.handle_rag_json(body)
                return
            self.send_error_json("Not found", HTTPStatus.NOT_FOUND)
        except RateLimitError as e:
            self.send_error_json(str(e), HTTPStatus.TOO_MANY_REQUESTS)
        except ValueError as e:
            self.send_error_json(str(e), HTTPStatus.BAD_REQUEST)
        except RuntimeError as e:
            print(f"[backend] POST {path}: {e}", file=sys.stderr, flush=True)
            self.send_error_json("Inference backend temporarily unavailable", HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as e:
            print(f"[error] POST {path}: {e}", file=sys.stderr, flush=True)
            self.send_error_json("Internal server error", HTTPStatus.INTERNAL_SERVER_ERROR)

    def handle_stats(self) -> None:
        assert POOL is not None
        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT current_setting('server_version');")
            pg_ver = cur.fetchone()[0]
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            row = cur.fetchone()
            pgvec_ver = row[0] if row else "unknown"
            cur.execute("SELECT COUNT(*) FROM chunks;")
            total = cur.fetchone()[0]
            cur.execute("SELECT category, COUNT(*) FROM chunks GROUP BY category ORDER BY COUNT(*) DESC;")
            by_category = {r[0]: r[1] for r in cur.fetchall()}
            cur.execute("SELECT COUNT(*) FROM book_sections;")
            book_sections = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM articles;")
            articles_count = cur.fetchone()[0]

        self.send_json(
            {
                "postgres_version": pg_ver,
                "pgvector_version": pgvec_ver,
                "total_chunks": total,
                "by_category": by_category,
                "book_sections": book_sections,
                "articles_count": articles_count,
                "backends": get_backends_status(),
            }
        )

    def handle_random(self, qs: dict) -> None:
        assert POOL is not None
        cat = qs.get("category", [""])[0]
        with POOL.connection() as conn, conn.cursor() as cur:
            if cat in VALID_CATEGORIES:
                cur.execute("SELECT id FROM chunks WHERE category = %s ORDER BY random() LIMIT 1;", (cat,))
            else:
                cur.execute("SELECT id FROM chunks ORDER BY random() LIMIT 1;")
            row = cur.fetchone()
        if not row:
            self.send_error_json("No chunks found", HTTPStatus.NOT_FOUND)
            return
        self.handle_chunk_detail(int(row[0]))

    def handle_chunk_detail(self, cid: int) -> None:
        assert POOL is not None
        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, chunk_id, category, type, src, date,
                       title_cs, subtitle_cs, text_cs,
                       title_en, subtitle_en, text_en,
                       gemma_norm, pca_gemma_x, pca_gemma_y
                FROM chunks WHERE id = %s;
                """,
                (cid,),
            )
            r = cur.fetchone()
        if not r:
            self.send_error_json(f"Chunk #{cid} not found", HTTPStatus.NOT_FOUND)
            return
        self.send_json(
            {
                "id": r[0], "chunk_id": r[1], "category": r[2], "type": r[3],
                "src": r[4], "date": r[5],
                "title_cs": r[6], "subtitle_cs": r[7], "text_cs": r[8],
                "title_en": r[9], "subtitle_en": r[10], "text_en": r[11],
                "gemma_norm": round(float(r[12]), 5),
                "pca": [round(float(r[13]), 5), round(float(r[14]), 5)],
            }
        )

    def handle_map(self) -> None:
        global MAP_CACHE
        if MAP_CACHE is not None:
            self.send_json(MAP_CACHE)
            return

        assert POOL is not None
        cat_map = {"ancap": 0, "anag": 1, "article": 2}
        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, pca_gemma_x, pca_gemma_y, category, title_cs, title_en, chunk_id FROM chunks ORDER BY id;"
            )
            rows = cur.fetchall()

        points = [
            [r[0], round(float(r[1]), 4), round(float(r[2]), 4), cat_map.get(r[3], 0), r[4], r[5], r[6]]
            for r in rows
        ]
        MAP_CACHE = {"model": "embeddinggemma_2", "count": len(points), "points": points}
        self.send_json(MAP_CACHE)

    def handle_books_toc(self) -> None:
        global BOOKS_TOC_CACHE
        if BOOKS_TOC_CACHE is not None:
            self.send_json(BOOKS_TOC_CACHE)
            return

        assert POOL is not None
        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT book_slug, book_title_cs, book_title_en, section_order,
                       title_cs, title_en, subtitle_cs, subtitle_en
                FROM book_sections
                ORDER BY book_slug, section_order;
                """
            )
            rows = cur.fetchall()

        books: dict[str, dict] = {}
        for slug, bcs, ben, order, tcs, ten, scs, sen in rows:
            book = books.setdefault(
                slug,
                {"slug": slug, "title_cs": bcs, "title_en": ben, "chapters": [], "total_sections": 0},
            )
            book["total_sections"] += 1
            if not book["chapters"] or book["chapters"][-1]["title_cs"] != tcs:
                book["chapters"].append(
                    {"title_cs": tcs, "title_en": ten, "sections": []}
                )
            book["chapters"][-1]["sections"].append(
                {
                    "order": order,
                    "title_cs": tcs,
                    "title_en": ten,
                    "subtitle_cs": scs,
                    "subtitle_en": sen,
                }
            )

        ordered = [books[s] for s in ("ancap", "anag") if s in books]
        BOOKS_TOC_CACHE = {"books": ordered}
        self.send_json(BOOKS_TOC_CACHE)

    def handle_book_section(self, slug: str, order: int) -> None:
        if slug not in ("ancap", "anag"):
            raise ValueError("Unknown book")
        assert POOL is not None
        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT book_slug, book_title_cs, book_title_en, section_order,
                       title_cs, title_en, subtitle_cs, subtitle_en, text_cs, text_en
                FROM book_sections
                WHERE book_slug = %s AND section_order = %s;
                """,
                (slug, order),
            )
            r = cur.fetchone()
            if not r:
                self.send_error_json("Section not found", HTTPStatus.NOT_FOUND)
                return
            cur.execute("SELECT COUNT(*) FROM book_sections WHERE book_slug = %s;", (slug,))
            total = cur.fetchone()[0]

        self.send_json(
            {
                "book_slug": r[0],
                "book_title_cs": r[1],
                "book_title_en": r[2],
                "order": r[3],
                "total_sections": total,
                "title_cs": r[4],
                "title_en": r[5],
                "subtitle_cs": r[6],
                "subtitle_en": r[7],
                "text_cs": r[8],
                "text_en": r[9],
            }
        )

    def handle_book_find(self, slug: str, qs: dict) -> None:
        if slug not in ("ancap", "anag"):
            raise ValueError("Unknown book")
        title = qs.get("title", [""])[0]
        subtitle = qs.get("subtitle", [""])[0]
        assert POOL is not None
        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT section_order FROM book_sections
                WHERE book_slug = %s AND title_cs = %s AND subtitle_cs = %s
                ORDER BY section_order LIMIT 1;
                """,
                (slug, title, subtitle),
            )
            r = cur.fetchone()
            if not r:
                cur.execute(
                    """
                    SELECT section_order FROM book_sections
                    WHERE book_slug = %s AND title_cs = %s
                    ORDER BY section_order LIMIT 1;
                    """,
                    (slug, title),
                )
                r = cur.fetchone()
        order = int(r[0]) if r else 0
        self.handle_book_section(slug, order)

    def handle_articles(self, qs: dict) -> None:
        assert POOL is not None
        limit = min(max(int(qs.get("limit", ["60"])[0]), 1), 200)
        offset = max(int(qs.get("offset", ["0"])[0]), 0)
        only_legit = qs.get("all", ["0"])[0] != "1"
        q = qs.get("q", [""])[0].strip()

        clauses = []
        params: list = []
        if only_legit:
            clauses.append("legit = TRUE")
        if q:
            clauses.append("(title_cs ILIKE %s OR title_en ILIKE %s)")
            like = f"%{q[:80]}%"
            params.extend([like, like])
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        with POOL.connection() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM articles {where_sql};", params)
            total = cur.fetchone()[0]
            cur.execute(
                f"""
                SELECT id, url, title_cs, title_en, date, legit
                FROM articles
                {where_sql}
                ORDER BY date DESC, id DESC
                LIMIT %s OFFSET %s;
                """,
                [*params, limit, offset],
            )
            rows = cur.fetchall()

        items = [
            {"id": r[0], "url": r[1], "title_cs": r[2], "title_en": r[3], "date": r[4], "legit": r[5]}
            for r in rows
        ]
        self.send_json({"total": total, "offset": offset, "limit": limit, "items": items})

    def _do_embed_search(self, body: dict) -> dict:
        assert POOL is not None
        text = str(body.get("query", "")).strip()
        if not text:
            raise ValueError("Enter a search query")
        if len(text) > 400:
            raise ValueError("Query too long (max 400 characters)")

        metric = body.get("metric", "ip")
        k = min(max(int(body.get("k", 8)), 1), 50)
        ef_search = min(max(int(body.get("ef_search", 64)), 10), 200)
        categories = body.get("categories") or body.get("types") or None
        use_prefix = body.get("use_prefix", True)
        prefix = None if use_prefix else ""

        if metric not in METRICS:
            raise ValueError(f"Unknown metric '{metric}'")

        vec, embed_ms = embed_with_llama(text=text, prefix=prefix)
        query_pos = project_vector_2d(vec)
        query_vec_str = to_pgvector(vec)

        with POOL.connection() as conn:
            results, sql_preview, query_ms = run_knn(
                conn=conn,
                metric=metric,
                query_vec_str=query_vec_str,
                query_chunk_id=None,
                k=k,
                ef_search=ef_search,
                categories=categories,
                src_filter=None,
                exclude_ids=[],
                exclude_title=None,
                exclude_src=None,
            )

        return {
            "mode": "text",
            "query": text,
            "model": "embeddinggemma_2",
            "model_label": MODEL_CFG["label"],
            "metric": metric,
            "k": k,
            "ef_search": ef_search,
            "embed_ms": embed_ms,
            "query_ms": query_ms,
            "query_pos": query_pos,
            "sql": sql_preview,
            "results": results,
        }

    def handle_embed_search(self, body: dict) -> None:
        self.send_json(self._do_embed_search(body))

    def handle_rag_json(self, body: dict) -> None:
        query = str(body.get("query", "")).strip()
        if not query:
            raise ValueError("Enter a question")
        if len(query) > 400:
            raise ValueError("Question too long (max 400 characters)")
        chunks = body.get("chunks")
        search_payload = None
        if not chunks:
            search_payload = self._do_embed_search(body)
            chunks = search_payload["results"]

        rag_chunks = min(max(int(body.get("rag_chunks", 6)), 1), 8)
        max_tokens = min(max(int(body.get("max_tokens", 256)), 64), 1024)
        lang = body.get("lang", "cs")
        use_llm_filter = bool(body.get("llm_filter", True))
        is_cs = lang == "cs" or (lang != "en" and looks_czech(query))

        with llm_slot():
            t_all = time.perf_counter()
            filter_ms = 0.0
            filter_scores: dict[str, float] = {}
            filter_model = FILTER_NAME
            cand_count = len(chunks)
            if use_llm_filter:
                kept, filter_ms, cand_count, filter_scores, filter_model = filter_chunks_with_reranker(
                    query, chunks, max_keep=rag_chunks, lang=lang
                )
            else:
                kept = chunks[:rag_chunks]

            if not kept:
                answer = (
                    "V poskytnutých textech jsem k této otázce nenašel přímou odpověď."
                    if is_cs
                    else "I did not find a direct answer to this question in the retrieved excerpts."
                )
                llm_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
            else:
                messages = build_rag_messages(query, kept, max_chunks=len(kept), lang=lang)
                answer = call_gemini(
                    messages,
                    max_tokens=max_tokens,
                    temperature=0.2,
                    top_p=0.9,
                    timeout=180,
                )
                llm_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
        self.send_json(
            {
                "query": query,
                "answer": answer,
                "llm_ms": llm_ms,
                "filter_ms": filter_ms,
                "filter_model": filter_model if use_llm_filter else None,
                "filter_scores": filter_scores,
                "filtered_from": cand_count,
                "filtered_kept": len(kept),
                "kept_ids": [c.get("id") for c in kept],
                "model": LLM_NAME,
                "search": search_payload,
            }
        )

    def handle_rag_stream(self, body: dict) -> None:
        query = str(body.get("query", "")).strip()
        if not query:
            raise ValueError("Enter a question")
        if len(query) > 400:
            raise ValueError("Question too long (max 400 characters)")
        chunks = body.get("chunks") or []
        if not chunks:
            raise ValueError("No context chunks provided")

        rag_chunks = min(max(int(body.get("rag_chunks", 6)), 1), 8)
        max_tokens = min(max(int(body.get("max_tokens", 256)), 64), 1024)
        lang = body.get("lang", "cs")
        use_llm_filter = bool(body.get("llm_filter", True))
        is_cs = lang == "cs" or (lang != "en" and looks_czech(query))

        with llm_slot():
            self.send_response(HTTPStatus.OK)
            self.send_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            t0 = time.perf_counter()
            try:
                cand_count = len(chunks)
                if use_llm_filter and len(chunks) > 1:
                    self.wfile.write(
                        f"data: {json.dumps({'phase': 'filtering', 'scored': 0, 'candidates': cand_count, 'model': FILTER_NAME})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

                    kept, filter_ms, cand_count, filter_scores, filter_model = filter_chunks_with_reranker(
                        query, chunks, max_keep=rag_chunks, lang=lang
                    )
                    self.wfile.write(
                        f"data: {json.dumps({'phase': 'filtered', 'candidates': cand_count, 'kept': len(kept), 'kept_ids': [c.get('id') for c in kept], 'filter_scores': filter_scores, 'filter_ms': filter_ms, 'model': filter_model})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()
                else:
                    kept = chunks[:rag_chunks]
                    self.wfile.write(
                        f"data: {json.dumps({'phase': 'filtered', 'candidates': len(kept), 'kept': len(kept), 'kept_ids': [c.get('id') for c in kept], 'filter_scores': {}, 'filter_ms': 0, 'model': None})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

                if not kept:
                    no_ans = (
                        "V poskytnutých textech jsem k této otázce nenašel přímou odpověď."
                        if is_cs
                        else "I did not find a direct answer to this question in the retrieved excerpts."
                    )
                    self.wfile.write(f"data: {json.dumps({'token': no_ans})}\n\n".encode("utf-8"))
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                    self.wfile.write(f"data: {json.dumps({'done': True, 'llm_ms': elapsed})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return

                messages = build_rag_messages(query, kept, max_chunks=len(kept), lang=lang)
                llm_req_body = build_gemini_payload(
                    messages,
                    max_tokens=max_tokens,
                    temperature=0.2,
                    top_p=0.9,
                    stream=True,
                )

                try:
                    req = gemini_request(body=llm_req_body)
                    upstream = urllib.request.urlopen(req, timeout=180)
                except urllib.error.HTTPError as e:
                    detail = e.read().decode("utf-8", errors="replace")[:300]
                    self.wfile.write(f"data: {json.dumps({'error': f'Gemini API HTTP {e.code}: {detail}'})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return
                except Exception as e:
                    self.wfile.write(f"data: {json.dumps({'error': f'LLM offline: {e}'})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return

                with upstream:
                    for raw_line in upstream:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            event_obj = json.loads(data_str)
                            token = extract_gemini_stream_text(event_obj)
                            if token:
                                self.wfile.write(f"data: {json.dumps({'token': token})}\n\n".encode("utf-8"))
                                self.wfile.flush()
                        except json.JSONDecodeError:
                            continue
                elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                self.wfile.write(f"data: {json.dumps({'done': True, 'llm_ms': elapsed})}\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_search(self, body: dict) -> None:
        assert POOL is not None
        mode = body.get("mode", "chunk")
        metric = body.get("metric", "ip")
        k = min(max(int(body.get("k", 8)), 1), 50)
        ef_search = min(max(int(body.get("ef_search", 64)), 10), 200)
        categories = body.get("categories") or body.get("types") or None
        src_filter = body.get("src") or None
        exclude_same_title = bool(body.get("exclude_same_title", False))
        exclude_same_src = bool(body.get("exclude_same_src", False))

        if metric not in METRICS:
            raise ValueError(f"Unknown metric '{metric}'")

        with POOL.connection() as conn:
            exclude_ids: list[int] = []
            exclude_title: str | None = None
            exclude_src: str | None = None
            query_chunk: dict | None = None
            query_vec_str: str | None = None
            query_chunk_id: int | None = None
            query_pos: list[float] | None = None

            if mode == "chunk":
                cid = int(body["chunk_id"])
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, chunk_id, category, type, src, date,
                               title_cs, subtitle_cs, text_cs,
                               title_en, subtitle_en, text_en,
                               pca_gemma_x, pca_gemma_y
                        FROM chunks WHERE id = %s;
                        """,
                        (cid,),
                    )
                    r = cur.fetchone()
                if not r:
                    raise ValueError(f"Chunk #{cid} not found")
                query_chunk = {
                    "id": r[0], "chunk_id": r[1], "category": r[2], "type": r[3],
                    "src": r[4], "date": r[5],
                    "title_cs": r[6], "subtitle_cs": r[7], "text_cs": r[8],
                    "title_en": r[9], "subtitle_en": r[10], "text_en": r[11],
                }
                query_pos = [round(float(r[12]), 4), round(float(r[13]), 4)]
                query_chunk_id = cid
                if not body.get("include_self", False):
                    exclude_ids = [cid]
                if exclude_same_title:
                    exclude_title = r[6]
                if exclude_same_src:
                    exclude_src = r[4]
            else:
                raise ValueError(f"Unknown mode '{mode}'")

            results, sql_preview, query_ms = run_knn(
                conn=conn,
                metric=metric,
                query_vec_str=query_vec_str,
                query_chunk_id=query_chunk_id,
                k=k,
                ef_search=ef_search,
                categories=categories,
                src_filter=src_filter,
                exclude_ids=exclude_ids,
                exclude_title=exclude_title,
                exclude_src=exclude_src,
            )

        self.send_json(
            {
                "mode": mode,
                "model": "embeddinggemma_2",
                "metric": metric,
                "k": k,
                "ef_search": ef_search,
                "query_ms": query_ms,
                "query_chunk": query_chunk,
                "query_pos": query_pos,
                "sql": sql_preview,
                "results": results,
            }
        )


def main() -> None:
    global POOL
    parser = argparse.ArgumentParser(description="PostgreSQL + pgvector + Gemma RAG Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--db", default="vectordb", help="PostgreSQL database name")
    parser.add_argument("--dsn", default=None, help="Optional full PostgreSQL DSN")
    args = parser.parse_args()

    dsn = args.dsn or f"dbname={args.db}"
    ro_dsn = f"{dsn} options='-c default_transaction_read_only=on'"
    POOL = ConnectionPool(conninfo=ro_dsn, min_size=2, max_size=12, open=True)
    load_pca_basis()

    server = ThreadingHTTPServer((args.host, args.port), VectorAPIHandler)
    print(
        f"Ancap Vector + RAG Server listening on http://{args.host}:{args.port}/ "
        f"(embed={GEMMA_URL}, filter={FILTER_URL} [{FILTER_NAME}], llm={LLM_URL} [{LLM_NAME}])",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        POOL.close()


if __name__ == "__main__":
    main()
