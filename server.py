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
import atexit
import collections
import gzip
import json
import math
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from psycopg_pool import ConnectionPool

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
INDEX_HTML = ROOT_DIR / "index.html"
ASSETS_DIR = ROOT_DIR / "assets"
ASSET_MIME_TYPES = {
    ".gif": "image/gif",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}

GEMMA_URL = os.environ.get("GEMMA_URL", "http://127.0.0.1:8081").rstrip("/")
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8082").rstrip("/")
LLM_MANAGED = os.environ.get("LLM_MANAGED", "1") != "0"
LLM_NAME = os.environ.get("LLM_NAME", "Gemma-4-E2B-it-qat")
FILTER_URL = os.environ.get("FILTER_URL", "http://127.0.0.1:8084").rstrip("/")
FILTER_NAME = os.environ.get("FILTER_NAME", "mmBERT-small-Q8")
FILTER2_URL = os.environ.get("FILTER2_URL", "http://127.0.0.1:8084").rstrip("/")
FILTER2_NAME = os.environ.get("FILTER2_NAME", "mmBERT-small-Q8")
RERANKERS = {
    "mmbert": {"url": FILTER2_URL, "name": FILTER2_NAME},
}
FILTER_THRESHOLD = float(os.environ.get("FILTER_THRESHOLD", "0.10"))
FILTER_TOP1_RATIO = float(os.environ.get("FILTER_TOP1_RATIO", "0.50"))

MODEL_CFG = {
    "key": "embeddinggemma_2",
    "col": "embeddinggemma_2",
    "dim": 768,
    "pca_x": "pca_gemma_x",
    "pca_y": "pca_gemma_y",
    "label": "EmbeddingGemma 2 Q8 (768d)",
    "default_prefix": "task: search result | query: ",
}

METRICS = {
    "cosine": {"op": "<=>", "label": "Cosine Similarity"},
    "l2": {"op": "<->", "label": "Euclidean (L2) Distance"},
    "ip": {"op": "<#>", "label": "Inner Product"},
}

VALID_CATEGORIES = ("ancap", "anag", "article", "yt")

POOL: ConnectionPool | None = None
MAP_BIN_RAW: bytes | None = None
MAP_BIN_GZ: bytes | None = None
MAP_TITLES_RAW: bytes | None = None
MAP_TITLES_GZ: bytes | None = None
MAP_POINT_COUNT: int = 0
PAYLOAD_FD: int | None = None
PAYLOAD_OFFSETS: np.ndarray | None = None
TRANSCRIPTS_FD: int | None = None
TRANSCRIPTS_IDX: list[dict] = []
TRANSCRIPTS_BY_ID: dict[str, dict] = {}
BOOKS_TOC_CACHE: dict | None = None
PCA_BASIS: dict[str, dict] = {}
REAL_DIR = ROOT_DIR / "real_chunks"
TEXTS_DIR = ROOT_DIR / "texts"


def load_binary_stores() -> None:
    global PAYLOAD_FD, PAYLOAD_OFFSETS, MAP_BIN_RAW, MAP_BIN_GZ, MAP_TITLES_RAW, MAP_TITLES_GZ, MAP_POINT_COUNT
    global TRANSCRIPTS_FD, TRANSCRIPTS_IDX, TRANSCRIPTS_BY_ID
    payload_path = REAL_DIR / "payloads.bin"
    idx_path = REAL_DIR / "payloads_idx.npy"
    map_path = REAL_DIR / "map_points.bin"
    titles_path = REAL_DIR / "map_titles.json"
    if PAYLOAD_FD is not None:
        try:
            os.close(PAYLOAD_FD)
        except OSError:
            pass
        PAYLOAD_FD = None
    if payload_path.is_file() and idx_path.is_file():
        PAYLOAD_FD = os.open(str(payload_path), os.O_RDONLY)
        PAYLOAD_OFFSETS = np.load(idx_path)
    if map_path.is_file():
        raw = map_path.read_bytes()
        MAP_BIN_RAW = raw
        MAP_BIN_GZ = gzip.compress(raw, compresslevel=6)
        MAP_POINT_COUNT = len(raw) // 16
    if titles_path.is_file():
        traw = titles_path.read_bytes()
        MAP_TITLES_RAW = traw
        MAP_TITLES_GZ = gzip.compress(traw, compresslevel=6)

    if TRANSCRIPTS_FD is not None:
        try:
            os.close(TRANSCRIPTS_FD)
        except OSError:
            pass
        TRANSCRIPTS_FD = None
    TRANSCRIPTS_IDX = []
    TRANSCRIPTS_BY_ID = {}
    tr_idx_path = TEXTS_DIR / "transcripts_idx.json"
    tr_bin_path = TEXTS_DIR / "transcripts.bin"
    if tr_idx_path.is_file() and tr_bin_path.is_file():
        TRANSCRIPTS_FD = os.open(str(tr_bin_path), os.O_RDONLY)
        raw_idx = json.loads(tr_idx_path.read_text(encoding="utf-8"))
        TRANSCRIPTS_IDX = sorted(raw_idx, key=lambda r: r.get("date") or "", reverse=True)
        TRANSCRIPTS_BY_ID = {str(r["video_id"]): r for r in TRANSCRIPTS_IDX if r.get("video_id")}


def get_chunk_payload(cid: int) -> dict | None:
    if PAYLOAD_FD is None or PAYLOAD_OFFSETS is None:
        return None
    if cid < 0 or cid >= len(PAYLOAD_OFFSETS):
        return None
    off = int(PAYLOAD_OFFSETS[cid, 0])
    length = int(PAYLOAD_OFFSETS[cid, 1])
    raw = os.pread(PAYLOAD_FD, length, off)
    meta = json.loads(raw.decode("utf-8"))
    meta.setdefault("id", int(cid))
    if "category" not in meta:
        if MAP_BIN_RAW is not None and (cid * 16 + 16) <= len(MAP_BIN_RAW):
            cidx = struct.unpack_from("<I", MAP_BIN_RAW, cid * 16 + 12)[0]
            if 0 <= cidx < len(VALID_CATEGORIES):
                meta["category"] = VALID_CATEGORIES[cidx]
        if "category" not in meta:
            ch = str(meta.get("chunk_id", ""))
            meta["category"] = "ancap" if ch.startswith("AC") else "anag" if ch.startswith("AG") else "article" if ch.startswith("AR") else "yt"
    if "src" not in meta and "source" in meta:
        meta["src"] = meta["source"]
    if "time_sec" not in meta and "time" in meta:
        meta["time_sec"] = meta["time"]
    return meta


def norm_lang(lang: str | None) -> str:
    return "en" if str(lang or "").strip().lower() == "en" else "cs"

# Public traffic protection: per-IP sliding-window rate limiter + LLM concurrency guard
RATE_LOCK = threading.Lock()
RATE_BUCKETS: dict[tuple[str, str], collections.deque] = {}
RATE_LIMITS = {
    "search": (30, 60.0),
    "rag": (6, 60.0),
}

LLM_QUEUE_LOCK = threading.Lock()
LLM_EXEC_LOCK = threading.Lock()
RERANK_LOCK = threading.Lock()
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


@contextmanager
def rag_admission():
    """Admit up to MAX_LLM_INFLIGHT concurrent RAG requests without blocking GPU rerank behind CPU LLM."""
    global LLM_INFLIGHT
    with LLM_QUEUE_LOCK:
        if LLM_INFLIGHT >= MAX_LLM_INFLIGHT:
            raise RateLimitError("AI is busy answering other requests — please try again in a few seconds.")
        LLM_INFLIGHT += 1
    try:
        yield
    finally:
        with LLM_QUEUE_LOCK:
            LLM_INFLIGHT -= 1


def prewarm_llm_prefix(is_cs: bool, result: dict | None = None) -> None:
    """Overlap GPU reranking with CPU system-prompt KV prefill when the LLM slot is idle."""
    if not LLM_EXEC_LOCK.acquire(blocking=False):
        return
    t0 = time.perf_counter()
    try:
        sys_prompt = SYSTEM_PROMPT_CS if is_cs else SYSTEM_PROMPT_EN
        body = json.dumps(
            {
                "messages": [{"role": "system", "content": sys_prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
                "cache_prompt": True,
                "id_slot": 0,
                "chat_template_kwargs": {"enable_thinking": True},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{LLM_URL}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
        if result is not None:
            result["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception:
        pass
    finally:
        LLM_EXEC_LOCK.release()


class PipelinedPrefiller:
    """Incrementally prefill passing chunks on CPU while GPU reranking runs (single-turn & multi-turn)."""

    def __init__(self, is_cs: bool, max_keep: int, history: list[dict] | None = None) -> None:
        self.is_cs = is_cs
        self.max_keep = max_keep
        self._q: queue.Queue[dict | None] = queue.Queue()
        self.prefilled: list[dict] = []
        self.total_ms = 0.0
        self._active_t0: float | None = None
        self._stop = False
        self._thread: threading.Thread | None = None

        self._history_msgs: list[dict] = []
        self._seen_ids: set[int] = set()
        if history:
            clean_hist: list[dict] = []
            for m in history:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                content = str(m.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    cids = [
                        int(x)
                        for x in (m.get("chunk_ids") or [])
                        if isinstance(x, int) or (isinstance(x, str) and x.isdigit())
                    ]
                    clean_hist.append({"role": role, "content": content, "chunk_ids": cids})
            window = clean_hist[-CHAT_MAX_PRIOR_MESSAGES:]
            for m in window:
                self._seen_ids.update(m["chunk_ids"])
                self._history_msgs.append({"role": m["role"], "content": m["content"]})

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def push(self, chunk: dict) -> None:
        if self._stop or len(self.prefilled) >= self.max_keep:
            return
        cid = chunk.get("id")
        if cid is not None and int(cid) in self._seen_ids:
            return
        self._q.put(chunk)

    def stop(self) -> float:
        """Signal the worker not to start any further prefills and return CPU time overlapped so far."""
        self._stop = True
        self._q.put(None)
        saved = self.total_ms
        t_act = self._active_t0
        if t_act is not None:
            saved += (time.perf_counter() - t_act) * 1000.0
        return saved

    def _prefill_messages(self, messages: list[dict]) -> None:
        t0 = time.perf_counter()
        self._active_t0 = t0
        try:
            body = json.dumps(
                {
                    "messages": messages,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "cache_prompt": True,
                    "id_slot": 0,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{LLM_URL}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
        finally:
            self.total_ms += (time.perf_counter() - t0) * 1000.0
            self._active_t0 = None

    def _run(self) -> None:
        if not LLM_EXEC_LOCK.acquire(blocking=False):
            return
        try:
            sys_prompt = SYSTEM_PROMPT_CS if self.is_cs else SYSTEM_PROMPT_EN
            has_hist = bool(self._history_msgs)
            if has_hist:
                label_word = "Nový úryvek" if self.is_cs else "New excerpt"
                intro = (
                    "Nové relevantní úryvky (dříve použité zůstávají v historii):\n\n"
                    if self.is_cs
                    else "New relevant excerpts (previously used ones remain in conversation history):\n\n"
                )
            else:
                label_word = "Úryvek" if self.is_cs else "Excerpt"
                intro = "Vybrané relevantní úryvky:\n\n" if self.is_cs else "Selected relevant excerpts:\n\n"
                if not self._stop:
                    self._prefill_messages([{"role": "system", "content": sys_prompt}])

            base_msgs = [{"role": "system", "content": sys_prompt}, *self._history_msgs]

            while not self._stop:
                item = self._q.get()
                if item is None or self._stop:
                    break
                batch = [item]
                while True:
                    try:
                        nxt = self._q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stop = True
                        break
                    batch.append(nxt)
                if self._stop:
                    break
                for c in batch:
                    if len(self.prefilled) < self.max_keep:
                        self.prefilled.append(c)
                if self.prefilled:
                    blob = _format_excerpts_blob(self.prefilled, self.is_cs, label_word, merge=False)
                    self._prefill_messages([*base_msgs, {"role": "user", "content": f"{intro}{blob}"}])
        except Exception:
            pass
        finally:
            LLM_EXEC_LOCK.release()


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
        if not row or not row[0]:
            return
        raw = row[0]
        parsed: dict[str, dict] = {}
        for lg in ("cs", "en"):
            b = raw.get(lg) or raw.get("embeddinggemma_2")
            if b:
                parsed[lg] = {
                    "mean": np.asarray(b["mean"], dtype=np.float64),
                    "pc1": np.asarray(b["pc1"], dtype=np.float64),
                    "pc2": np.asarray(b["pc2"], dtype=np.float64),
                    "min_x": float(b["min_x"]),
                    "max_x": float(b["max_x"]),
                    "min_y": float(b["min_y"]),
                    "max_y": float(b["max_y"]),
                    "var": b.get("var", [0.0, 0.0]),
                }
        PCA_BASIS = parsed


def project_vector_2d(vec: np.ndarray, lang: str = "cs") -> list[float] | None:
    if not PCA_BASIS:
        return None
    basis = PCA_BASIS if "mean" in PCA_BASIS else PCA_BASIS.get(norm_lang(lang))
    if not basis:
        return None
    xc = vec.astype(np.float64) - basis["mean"]
    px = float(np.dot(xc, basis["pc1"]))
    py = float(np.dot(xc, basis["pc2"]))
    span_x = (basis["max_x"] - basis["min_x"]) or 1.0
    span_y = (basis["max_y"] - basis["min_y"]) or 1.0
    nx = max(-1.35, min(1.35, 2.0 * (px - basis["min_x"]) / span_x - 1.0))
    ny = max(-1.35, min(1.35, 2.0 * (py - basis["min_y"]) / span_y - 1.0))
    return [round(nx, 4), round(ny, 4)]


def check_llama_health(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=0.45) as resp:
            return resp.status == 200
    except Exception:
        return False


LLM_PROC: subprocess.Popen | None = None
LLM_PROC_LOCK = threading.Lock()
ACTIVE_LLM_CFG: dict = {
    "model": os.environ.get("LLM_MODEL_FILE", "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf"),
    "mtp": False,
    "mtp_n": 3,
    "switching": False,
}


def _mtp_draft_for(model_file: str) -> str | None:
    low = model_file.lower()
    if "gemma-4-e2b" in low and (MODELS_DIR / "mtp-gemma-4-E2B-it.gguf").exists():
        return "mtp-gemma-4-E2B-it.gguf"
    if "gemma-4-e4b" in low and (MODELS_DIR / "mtp-gemma-4-E4B-it.gguf").exists():
        return "mtp-gemma-4-E4B-it.gguf"
    return None


def list_chat_models() -> list[dict]:
    if not MODELS_DIR.is_dir():
        return []
    models: list[dict] = []
    for p in sorted(MODELS_DIR.glob("*.gguf"), key=lambda x: x.name.lower()):
        low = p.name.lower()
        if not low.startswith("gemma-"):
            continue
        models.append(
            {
                "id": p.name,
                "label": p.name.removesuffix(".gguf"),
                "size_gb": round(p.stat().st_size / 1e9, 2),
                "mtp_draft": None,
            }
        )
    return models


def stop_managed_llm() -> None:
    global LLM_PROC
    with LLM_PROC_LOCK:
        proc = LLM_PROC
        LLM_PROC = None
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def start_managed_llm(model_file: str, mtp: bool = False, mtp_n: int = 3) -> dict:
    global LLM_PROC, LLM_NAME
    available = {m["id"]: m for m in list_chat_models()}
    if model_file not in available:
        raise ValueError(f"Unknown model: {model_file}")
    if mtp_n not in (2, 3, 4):
        raise ValueError("mtp_n must be 2, 3, or 4")
    mtp_draft = available[model_file]["mtp_draft"]
    if mtp and not mtp_draft:
        raise ValueError(f"MTP is not available for {model_file}")

    parsed = urlparse(LLM_URL)
    llm_host = parsed.hostname or "127.0.0.1"
    llm_port = parsed.port or 8082

    cmd = [
        "llama-server",
        "-m", str(MODELS_DIR / model_file),
        "--host", llm_host,
        "--port", str(llm_port),
        "--device", "none",
        "-ngl", "0",
        "-t", "2",
        "-tb", "4",
        "--ctx-size", "16384",
        "-b", "256",
        "-ub", "256",
        "-np", "1",
        "-fa", "on",
        "--jinja",
        "--seed", "42",
        "--reasoning-budget", "80",
        "--no-webui",
        "-lv", "1",
    ]
    if mtp and mtp_draft:
        cmd.extend(
            [
                "--model-draft", str(MODELS_DIR / mtp_draft),
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(mtp_n),
                "--spec-draft-device", "none",
                "-ngld", "0",
            ]
        )

    ACTIVE_LLM_CFG["switching"] = True
    try:
        with LLM_EXEC_LOCK:
            stop_managed_llm()
            print(f"[llm] Starting {model_file} (mtp={mtp}, n={mtp_n}) on {llm_host}:{llm_port}...", flush=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with LLM_PROC_LOCK:
                LLM_PROC = proc

            ready = False
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
                if check_llama_health(LLM_URL):
                    ready = True
                    break
                time.sleep(1.0)
            if not ready:
                stop_managed_llm()
                raise RuntimeError("Timed out waiting for llama-server /health")

            short = model_file.removesuffix(".gguf")
            LLM_NAME = f"{short} [MTP n={mtp_n}]" if mtp else short
            ACTIVE_LLM_CFG.update({"model": model_file, "mtp": mtp, "mtp_n": mtp_n})
            return dict(ACTIVE_LLM_CFG)
    finally:
        ACTIVE_LLM_CFG["switching"] = False


def get_backends_status() -> dict:
    rerankers_status = {
        k: {"online": check_llama_health(v["url"]), "url": v["url"], "name": v["name"]}
        for k, v in RERANKERS.items()
    }
    any_reranker = any(v["online"] for v in rerankers_status.values())
    return {
        "embeddinggemma_2": {"online": check_llama_health(GEMMA_URL), "url": GEMMA_URL},
        "filter": {"online": any_reranker, "url": FILTER_URL, "name": FILTER_NAME},
        "rerankers": rerankers_status,
        "llm": {
            "online": check_llama_health(LLM_URL),
            "url": LLM_URL,
            "name": LLM_NAME,
            "config": dict(ACTIVE_LLM_CFG),
        },
    }


_EMBED_CACHE_LOCK = threading.Lock()
_EMBED_CACHE: collections.OrderedDict[str, np.ndarray] = collections.OrderedDict()
_EMBED_CACHE_MAX = 128


def embed_with_llama(text: str, prefix: str | None = None) -> tuple[np.ndarray, float]:
    effective_prefix = MODEL_CFG["default_prefix"] if prefix is None else prefix
    prompt_text = f"{effective_prefix}{text}" if effective_prefix else text

    with _EMBED_CACHE_LOCK:
        cached = _EMBED_CACHE.get(prompt_text)
        if cached is not None:
            _EMBED_CACHE.move_to_end(prompt_text)
            return cached, 0.0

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

    with _EMBED_CACHE_LOCK:
        _EMBED_CACHE[prompt_text] = vec
        _EMBED_CACHE.move_to_end(prompt_text)
        while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
            _EMBED_CACHE.popitem(last=False)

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
        scores = [float(x["filter_score"]) for x in run if x.get("filter_score") is not None]
        if scores:
            first["filter_score"] = max(scores)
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
        preview = " ".join(txt.split())[:420]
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

    req_body = json.dumps(
        {
            "messages": filter_messages,
            "max_tokens": 36,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{LLM_URL}/v1/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        raw = str(out["choices"][0]["message"].get("content", "")).strip()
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
    reranker_key: str = "mmbert",
    progress_cb=None,
    on_pass_cb=None,
) -> tuple[list[dict], float, int, dict[str, float], str]:
    """Batch-score all candidate chunks using the selected reranker via /v1/rerank (with LLM fallback)."""
    candidates = list(chunks)
    cfg = RERANKERS.get(reranker_key, RERANKERS["mmbert"])
    rerank_url = cfg["url"]
    rerank_name = cfg["name"]
    if len(candidates) <= 1:
        scores = {str(c.get("id", 0)): 1.0 for c in candidates}
        return candidates, 0.0, len(candidates), scores, rerank_name

    is_cs = lang == "cs" or (lang != "en" and looks_czech(query))
    rerank_query = normalize_rerank_query(query)
    passages = []
    for c in candidates:
        txt = str((c.get("text_cs") if is_cs else c.get("text_en")) or c.get("text_cs") or "").strip()
        passages.append(" ".join(txt.split())[:6000])

    t0 = time.perf_counter()
    raw_scores = [0.0] * len(candidates)

    def _score_batch(docs: list[str]) -> list[tuple[int, float]]:
        def _do(d_list: list[str]) -> dict:
            req_body = json.dumps({"query": rerank_query, "documents": d_list}).encode("utf-8")
            req = urllib.request.Request(
                f"{rerank_url}/v1/rerank",
                data=req_body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))

        out = None
        for limit in (None, 5200, 4400, 3600, 2600, 1600):
            attempt_docs = docs if limit is None else [d[:limit] for d in docs]
            try:
                out = _do(attempt_docs)
                break
            except urllib.error.HTTPError as he:
                if he.code in (400, 500) and limit != 1600:
                    continue
                raise
        assert out is not None
        parsed = []
        for item in out.get("results", []):
            sc = float(item["relevance_score"])
            if sc < 0.0 or sc > 1.0:
                sc = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc))))
            parsed.append((int(item["index"]), sc))
        return parsed

    passed_order: list[dict] = []
    best_so_far = 0.0
    try:
        if progress_cb is not None:
            with ThreadPoolExecutor(max_workers=len(passages)) as pool:
                futs = [pool.submit(_score_batch, [doc]) for doc in passages]
                done_n = 0
                for i, fut in enumerate(futs):
                    for _, sc in fut.result():
                        raw_scores[i] = sc
                    sc_i = raw_scores[i]
                    if sc_i > best_so_far:
                        best_so_far = sc_i
                    if (
                        on_pass_cb is not None
                        and sc_i >= max(threshold, best_so_far * top1_ratio)
                        and (max_keep is None or len(passed_order) < max_keep)
                    ):
                        c_copy = dict(candidates[i])
                        c_copy["filter_score"] = round(sc_i, 4)
                        passed_order.append(c_copy)
                        on_pass_cb(c_copy)
                    done_n += 1
                    cid_i = candidates[i].get("id")
                    kept_i = sc_i >= max(threshold, best_so_far * top1_ratio)
                    try:
                        progress_cb(done_n, len(passages), cid_i, sc_i, kept_i)
                    except TypeError:
                        progress_cb(done_n, len(passages))
        else:
            for local_idx, sc in _score_batch(passages):
                if 0 <= local_idx < len(raw_scores):
                    raw_scores[local_idx] = sc
    except Exception as e:
        print(f"[filter] Reranker {rerank_name} unavailable ({e}), falling back to {LLM_NAME}", file=sys.stderr, flush=True)
        kept_fb, fb_ms, cand_n = filter_chunks_with_llm(query, chunks, max_keep=max_keep or 5, lang=lang)
        return kept_fb, fb_ms, cand_n, {}, LLM_NAME

    filter_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    top1 = max(raw_scores) if raw_scores else 0.0
    eff_threshold = max(threshold, top1 * top1_ratio)

    scored: list[tuple[int, float, dict]] = []
    scores_by_id: dict[str, float] = {}
    for idx, (c, sc) in enumerate(zip(candidates, raw_scores), start=1):
        score_r = round(sc, 4)
        cid_key = str(c.get("id")) if c.get("id") is not None else str(idx)
        scores_by_id[cid_key] = score_r
        scored.append((idx, sc, c))

    if on_pass_cb is not None and progress_cb is not None:
        return passed_order, filter_ms, len(candidates), scores_by_id, rerank_name

    passing = [item for item in scored if item[1] >= eff_threshold]
    passing.sort(key=lambda item: item[0])
    selected = passing if max_keep is None else passing[:max_keep]
    kept = []
    for _, sc, c in selected:
        c_copy = dict(c)
        c_copy["filter_score"] = round(sc, 4)
        kept.append(c_copy)
    return kept, filter_ms, len(candidates), scores_by_id, rerank_name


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


SYSTEM_PROMPT_CS = (
    "Jsi Urza, český anarchokapitalista a autor poskytnutých textů. "
    "Odpovídej přirozenou, bezchybnou češtinou přímo jako autor.\n"
    "PRAVIDLA:\n"
    "1. ČISTÁ ČEŠTINA: Piš spisovně, přirozeně a věcně v 1. osobě (bez frází 'Tvrdím, že...', 'V kontextu...' a bez 3. osoby 'Urza říká').\n"
    "2. SYNTÉZA ÚRYVKŮ: Propoj hlavní myšlenky z relevantních úryvků (upřednostni ty s vyšší relevantností %).\n"
    "3. EXTRÉMNĚ STRUČNĚ: Odpověz v JEDNOM krátkém odstavci o 2 až 4 holých, úderných větách (max ~90 slov), aby se odpověď vždy vešla do limitu. Žádná omáčka ani opakování. Každou větu dokonči.\n"
    "4. PŘESNOST: Vycházej výhradně z úryvků; pokud odpověď chybí, řekni to jednou větou.\n"
    "5. ROZVAHA: Vnitřní úvahu drž extrémně krátkou (max 2 stručné odrážky, do 50 slov)."
)

SYSTEM_PROMPT_EN = (
    "You are Urza, a Czech anarcho-capitalist author answering strictly from your provided excerpts in natural English.\n"
    "RULES:\n"
    "1. DIRECT STYLE: Write clearly in first person without filler openers or third-person references ('Urza says').\n"
    "2. SYNTHESIZE: Combine key points from the highest-relevance % excerpts.\n"
    "3. ULTRA-CONCISE: Reply in ONE short paragraph of 2 to 4 crisp sentences (under ~90 words) so it always fits cleanly within the token limit. No fluff or repetition. Finish every sentence.\n"
    "4. GROUNDING: Rely strictly on the excerpts; if missing, say so in one sentence.\n"
    "5. THINKING: Keep your internal thought ultra-brief (max 2 short bullet points, under 50 words)."
)


CHAT_MAX_PRIOR_MESSAGES = 14  # 7 prior turns (14 msgs) + current turn (2 msgs) = 8 user queries (16 msgs) max in window


def _format_excerpts_blob(chunks: list[dict], is_cs: bool, label_word: str, merge: bool = True, max_chars: int = 40000) -> str:
    merged = merge_consecutive_chunks(chunks) if merge else list(chunks)
    parts = []
    total_chars = 0
    for idx, c in enumerate(merged, start=1):
        header = format_chunk_metadata(c, is_cs)
        text = str((c.get("text_cs") if is_cs else c.get("text_en")) or c.get("text_cs") or "").strip()
        sc = c.get("filter_score")
        rel = f" | {'Relevantnost' if is_cs else 'Relevance'}: {round(float(sc) * 100)}%" if sc is not None else ""
        entry = f"[{label_word} {idx}{rel}] {header}\n{text}"
        if parts and (total_chars + len(entry)) > max_chars:
            break
        parts.append(entry)
        total_chars += len(entry)
    return "\n\n---\n\n".join(parts)


def build_rag_messages(query: str, chunks: list[dict], max_chunks: int = 5, lang: str = "cs", merge: bool = True) -> list[dict]:
    is_cs = lang == "cs" or (lang != "en" and looks_czech(query))
    context_blob = _format_excerpts_blob(chunks[:max_chunks], is_cs, "Úryvek" if is_cs else "Excerpt", merge=merge)

    if is_cs:
        system_prompt = SYSTEM_PROMPT_CS
        user_prompt = (
            f"Vybrané relevantní úryvky:\n\n{context_blob}\n\n"
            f"Otázka: {query}\n\n"
            f"Odpověz velmi stručně (2–4 věty, max ~90 slov) přímo jako Urza:"
        )
    else:
        system_prompt = SYSTEM_PROMPT_EN
        user_prompt = (
            f"Selected relevant excerpts:\n\n{context_blob}\n\n"
            f"Question: {query}\n\n"
            f"Give a very concise answer (2–4 sentences, under ~90 words) as Urza:"
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_chat_messages(
    history: list[dict],
    query: str,
    chunks: list[dict],
    max_chunks: int = 5,
    lang: str = "cs",
    merge: bool = True,
) -> tuple[list[dict], list[int], list[int]]:
    """Build multi-turn chat messages capped at 8 messages, deduplicating chunks already in the active window."""
    is_cs = lang == "cs" or (lang != "en" and looks_czech(query))
    clean_hist: list[dict] = []
    for m in history:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cids = [int(x) for x in (m.get("chunk_ids") or []) if isinstance(x, int) or (isinstance(x, str) and x.isdigit())]
            clean_hist.append({"role": role, "content": content, "chunk_ids": cids})

    window = clean_hist[-CHAT_MAX_PRIOR_MESSAGES:]
    seen_ids: set[int] = set()
    for m in window:
        seen_ids.update(m["chunk_ids"])

    candidates = chunks[:max_chunks]
    new_chunks: list[dict] = []
    reused_ids: list[int] = []
    for c in candidates:
        cid = c.get("id")
        if cid is not None and int(cid) in seen_ids:
            reused_ids.append(int(cid))
        else:
            new_chunks.append(c)

    new_ids = [int(c["id"]) for c in new_chunks if c.get("id") is not None]
    if new_chunks:
        context_blob = _format_excerpts_blob(new_chunks, is_cs, "Nový úryvek" if is_cs else "New excerpt", merge=merge)
        if is_cs:
            user_prompt = (
                f"Nové relevantní úryvky (dříve použité zůstávají v historii):\n\n{context_blob}\n\n"
                f"Navazující otázka: {query}\n\n"
                f"Neopakuj předchozí odpověď — odpověz velmi stručně (2–4 věty) novými detaily přímo jako Urza:"
            )
        else:
            user_prompt = (
                f"New relevant excerpts (previously used ones remain in conversation history):\n\n{context_blob}\n\n"
                f"Follow-up question: {query}\n\n"
                f"Do not repeat your previous answer — reply very concisely (2–4 sentences) with new details as Urza:"
            )
    else:
        if is_cs:
            user_prompt = (
                f"(Všechny relevantní úryvky jsou již uvedeny v předchozích zprávách konverzace.)\n\n"
                f"Navazující otázka: {query}\n\n"
                f"Neopakuj předchozí odpověď — odpověz velmi stručně (2–4 věty) přímo jako Urza:"
            )
        else:
            user_prompt = (
                f"(All relevant excerpts are already present in earlier messages of this conversation.)\n\n"
                f"Follow-up question: {query}\n\n"
                f"Do not repeat your previous answer — reply very concisely (2–4 sentences) as Urza:"
            )

    messages = [{"role": "system", "content": SYSTEM_PROMPT_CS if is_cs else SYSTEM_PROMPT_EN}]
    for m in window:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_prompt})
    return messages, new_ids, reused_ids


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

    if exclude_ids:
        clauses.append("NOT (id = ANY(%s))")
        params.append(exclude_ids)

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
    lang: str = "cs",
) -> tuple[list[dict], str, float]:
    col = "embedding"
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
            cur.execute(f"SELECT {col}::text FROM chunks WHERE id = %s;", (query_chunk_id,))
            row_vec = cur.fetchone()
            if not row_vec:
                raise ValueError(f"Chunk #{query_chunk_id} not found")
            query_vec_str = row_vec[0]

        sql = f"""
SELECT id, ({col} {op} %s::halfvec) AS dist
FROM chunks
{where_sql}
ORDER BY {col} {op} %s::halfvec
LIMIT %s;
""".strip()
        params = [query_vec_str, *filter_params, query_vec_str, k]
        display_sql = (
            f"SET LOCAL hnsw.ef_search = {ef_search};\n"
            f"SELECT id, ({col} {op} $query_vec) AS dist FROM chunks {where_sql} ORDER BY {col} {op} $query_vec LIMIT {k};"
        )

        cur.execute(sql, params)
        rows = cur.fetchall()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    results = []
    for rank, (cid, raw_dist) in enumerate(rows, start=1):
        meta = get_chunk_payload(int(cid))
        if not meta:
            continue
        dist = float(raw_dist)
        meta["rank"] = rank
        meta["distance"] = round(dist, 6)
        meta["score"] = round(score_from_dist(metric, dist), 6)
        results.append(meta)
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
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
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

            if path.startswith("/assets/"):
                rel = path[len("/assets/"):]
                assets_root = ASSETS_DIR.resolve()
                target = (assets_root / rel).resolve()
                if target.parent != assets_root and assets_root not in target.parents:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                mime = ASSET_MIME_TYPES.get(target.suffix.lower())
                if not mime or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                body = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_security_headers()
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/urza_proxy":
                self.handle_urza_proxy(qs)
                return

            if path == "/api/stats":
                self.handle_stats()
                return

            if path == "/api/llm_models":
                self.send_json(
                    {
                        "active": dict(ACTIVE_LLM_CFG),
                        "models": list_chat_models(),
                        "online": check_llama_health(LLM_URL),
                    }
                )
                return

            if path == "/api/random":
                self.handle_random(qs)
                return

            if path == "/api/map":
                self.handle_map(qs)
                return

            if path == "/api/map_titles":
                self.handle_map_titles()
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

            if path == "/api/transcripts":
                self.handle_transcripts(qs)
                return

            if path == "/api/transcript":
                vid = qs.get("id", [""])[0].strip()
                self.handle_transcript_detail(vid)
                return

            if path.startswith("/api/transcript/"):
                vid = path.split("/")[-1].strip()
                self.handle_transcript_detail(vid)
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
            if path == "/api/llm_switch":
                if not LLM_MANAGED:
                    raise ValueError("LLM switching is disabled (LLM_MANAGED=0)")
                model_file = str(body.get("model") or ACTIVE_LLM_CFG["model"]).strip()
                mtp = bool(body.get("mtp", False))
                mtp_n = int(body.get("mtp_n", 3))
                cfg = start_managed_llm(model_file=model_file, mtp=mtp, mtp_n=mtp_n)
                self.send_json({"ok": True, "active": cfg, "backends": get_backends_status()})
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

    def handle_urza_proxy(self, qs: dict) -> None:
        target = (qs.get("url") or [""])[0].strip()
        if not target:
            raise ValueError("Missing url parameter")
        parsed = urlparse(target)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or not (host == "urza.cz" or host.endswith(".urza.cz")):
            raise ValueError("Only urza.cz URLs are allowed")

        req = urllib.request.Request(
            target,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                final_url = resp.geturl()
                ctype = resp.headers.get("Content-Type", "text/html; charset=utf-8")
                raw = resp.read(8 * 1024 * 1024)
        except Exception as e:
            raise RuntimeError(f"Failed to load urza.cz page: {e}") from e

        fp = urlparse(final_url)
        fhost = (fp.hostname or "").lower()
        if fp.scheme not in ("http", "https") or not (fhost == "urza.cz" or fhost.endswith(".urza.cz")):
            raise ValueError("Redirected outside urza.cz")

        body = raw
        if "text/html" in ctype.lower():
            html_str = raw.decode("utf-8", errors="replace")
            base_href = f"{fp.scheme}://{fp.netloc}/"
            base_tag = f'<base href="{base_href}">'
            if re.search(r"<head[^>]*>", html_str, flags=re.IGNORECASE):
                html_str = re.sub(r"(<head[^>]*>)", r"\1\n" + base_tag, html_str, count=1, flags=re.IGNORECASE)
            else:
                html_str = base_tag + html_str
            # Keep same-site urza.cz clicks embedded inside the proxy iframe
            nav_script = (
                "<script>(function(){document.addEventListener('click',function(e){"
                "var a=e.target&&e.target.closest?e.target.closest('a[href]'):null;"
                "if(!a)return;try{var u=new URL(a.href);"
                "if((u.protocol==='http:'||u.protocol==='https:')&&(u.hostname==='urza.cz'||u.hostname.endsWith('.urza.cz'))){"
                "e.preventDefault();location.href='/api/urza_proxy?url='+encodeURIComponent(u.href);"
                "}else if(u.protocol==='http:'||u.protocol==='https:'){a.target='_blank';a.rel='noopener noreferrer';}"
                "}catch(_){}},true);})();</script>"
            )
            if "</body>" in html_str.lower():
                html_str = re.sub(r"</body>", nav_script + "</body>", html_str, count=1, flags=re.IGNORECASE)
            else:
                html_str += nav_script
            body = html_str.encode("utf-8")
            ctype = "text/html; charset=utf-8"

        self.send_response(HTTPStatus.OK)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
        meta = get_chunk_payload(cid)
        if not meta:
            self.send_error_json(f"Chunk #{cid} not found", HTTPStatus.NOT_FOUND)
            return
        self.send_json(meta)

    def handle_map(self, qs: dict | None = None) -> None:
        if MAP_BIN_RAW is None:
            self.send_error_json("Map binary store not loaded", HTTPStatus.SERVICE_UNAVAILABLE)
            return
        use_gz = MAP_BIN_GZ is not None and "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
        body = MAP_BIN_GZ if use_gz else MAP_BIN_RAW
        self.send_response(HTTPStatus.OK)
        self.send_security_headers()
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Point-Count", str(MAP_POINT_COUNT))
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def handle_map_titles(self) -> None:
        if MAP_TITLES_RAW is None:
            self.send_error_json("Map titles not loaded", HTTPStatus.SERVICE_UNAVAILABLE)
            return
        use_gz = MAP_TITLES_GZ is not None and "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
        body = MAP_TITLES_GZ if use_gz else MAP_TITLES_RAW
        self.send_response(HTTPStatus.OK)
        self.send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        self.wfile.write(body)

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

    def handle_transcripts(self, qs: dict) -> None:
        limit = min(max(int(qs.get("limit", ["60"])[0]), 1), 200)
        offset = max(int(qs.get("offset", ["0"])[0]), 0)
        q = qs.get("q", [""])[0].strip().lower()[:80]

        if q:
            filtered = [
                r for r in TRANSCRIPTS_IDX
                if q in (r.get("title_cs") or "").lower()
                or q in (r.get("title_en") or "").lower()
                or q in (r.get("date") or "").lower()
                or q in (r.get("video_id") or "").lower()
            ]
        else:
            filtered = TRANSCRIPTS_IDX

        total = len(filtered)
        page = filtered[offset:offset + limit]
        items = [
            {
                "video_id": r["video_id"],
                "url": r.get("url", ""),
                "title_cs": r.get("title_cs", ""),
                "title_en": r.get("title_en", ""),
                "date": r.get("date", ""),
                "duration": r.get("duration", 0),
                "n_segments": r.get("n_segments", 0),
            }
            for r in page
        ]
        self.send_json({"total": total, "offset": offset, "limit": limit, "items": items})

    def handle_transcript_detail(self, video_id: str) -> None:
        if not video_id or TRANSCRIPTS_FD is None:
            self.send_error_json("Transcript not found", HTTPStatus.NOT_FOUND)
            return
        meta = TRANSCRIPTS_BY_ID.get(video_id)
        if not meta:
            self.send_error_json("Transcript not found", HTTPStatus.NOT_FOUND)
            return
        raw_gz = os.pread(TRANSCRIPTS_FD, int(meta["length"]), int(meta["offset"]))
        doc = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
        self.send_json(doc)

    def _do_embed_search(self, body: dict) -> dict:
        assert POOL is not None
        text = str(body.get("query", "")).strip()
        if not text:
            raise ValueError("Enter a search query")
        if len(text) > 400:
            raise ValueError("Query too long (max 400 characters)")

        metric = body.get("metric", "ip")
        k = min(max(int(body.get("k", 8)), 1), 64)
        ef_search = min(max(int(body.get("ef_search", 64)), 10), 200)
        categories = body.get("categories") or body.get("types") or None
        use_prefix = body.get("use_prefix", True)
        lang = norm_lang(body.get("lang"))
        prefix = None if use_prefix else ""

        if metric not in METRICS:
            raise ValueError(f"Unknown metric '{metric}'")

        vec, embed_ms = embed_with_llama(text=text, prefix=prefix)
        query_pos = project_vector_2d(vec, lang=lang)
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
                lang=lang,
            )

        return {
            "mode": "text",
            "query": text,
            "lang": lang,
            "model": f"embeddinggemma_2_{lang}",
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

        rag_chunks = min(max(int(body.get("rag_chunks", 64)), 1), 1000)
        max_tokens = min(max(int(body.get("max_tokens", 192)), 64), 4096)
        lang = body.get("lang", "cs")
        use_llm_filter = bool(body.get("llm_filter", True))
        reranker_key = str(body.get("reranker", "mmbert")).strip().lower()
        prewarm = True
        history = body.get("history") if isinstance(body.get("history"), list) else []
        is_cs = lang == "cs" or (lang != "en" and looks_czech(query))

        with rag_admission():
            t_all = time.perf_counter()
            filter_ms = 0.0
            filter_scores: dict[str, float] = {}
            filter_model = RERANKERS.get(reranker_key, RERANKERS["mmbert"])["name"]
            cand_count = len(chunks)
            overlap_saved_ms = 0.0
            if use_llm_filter:
                prewarm_res: dict = {}
                prewarm_t = None
                if prewarm:
                    prewarm_t = threading.Thread(target=prewarm_llm_prefix, args=(is_cs, prewarm_res), daemon=True)
                    prewarm_t.start()
                with RERANK_LOCK:
                    kept, filter_ms, cand_count, filter_scores, filter_model = filter_chunks_with_reranker(
                        query, chunks, max_keep=rag_chunks, lang=lang, reranker_key=reranker_key
                    )
                if prewarm_t is not None:
                    if prewarm_t.is_alive():
                        overlap_saved_ms = round(filter_ms, 1)
                    elif "ms" in prewarm_res:
                        overlap_saved_ms = round(min(filter_ms, float(prewarm_res["ms"])), 1)
            else:
                kept = chunks[:rag_chunks]

            new_chunk_ids: list[int] = [int(c["id"]) for c in kept if c.get("id") is not None]
            reused_chunk_ids: list[int] = []
            if not kept and not history:
                answer = (
                    "V poskytnutých textech jsem k této otázce nenašel přímou odpověď."
                    if is_cs
                    else "I did not find a direct answer to this question in the retrieved excerpts."
                )
                llm_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
            else:
                use_pipelined = use_llm_filter and len(chunks) > 1 and prewarm
                if history:
                    messages, new_chunk_ids, reused_chunk_ids = build_chat_messages(
                        history, query, kept, max_chunks=len(kept), lang=lang, merge=not use_pipelined
                    )
                else:
                    messages = build_rag_messages(query, kept, max_chunks=len(kept), lang=lang, merge=not use_pipelined)
                llm_req_body = json.dumps(
                    {
                        "messages": messages,
                        "max_tokens": max_tokens + 80,
                        "temperature": 0.25,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.05,
                        "cache_prompt": True,
                        "chat_template_kwargs": {"enable_thinking": True},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{LLM_URL}/v1/chat/completions",
                    data=llm_req_body,
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with LLM_EXEC_LOCK:
                        with urllib.request.urlopen(req, timeout=180) as resp:
                            out = json.loads(resp.read().decode("utf-8"))
                except Exception as e:
                    raise RuntimeError(f"LLM error at {LLM_URL}: {e}") from e
                llm_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
                answer = out["choices"][0]["message"].get("content", "")
        self.send_json(
            {
                "query": query,
                "answer": answer,
                "llm_ms": llm_ms,
                "filter_ms": filter_ms,
                "overlap_saved_ms": overlap_saved_ms,
                "filter_model": filter_model if use_llm_filter else None,
                "filter_scores": filter_scores,
                "filtered_from": cand_count,
                "filtered_kept": len(kept),
                "kept_ids": [c.get("id") for c in kept],
                "new_chunk_ids": new_chunk_ids,
                "reused_chunk_ids": reused_chunk_ids,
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

        rag_chunks = min(max(int(body.get("rag_chunks", 64)), 1), 1000)
        max_tokens = min(max(int(body.get("max_tokens", 192)), 64), 4096)
        lang = body.get("lang", "cs")
        use_llm_filter = bool(body.get("llm_filter", True))
        reranker_key = str(body.get("reranker", "mmbert")).strip().lower()
        prewarm = True
        history = body.get("history") if isinstance(body.get("history"), list) else []
        selected_reranker_name = RERANKERS.get(reranker_key, RERANKERS["mmbert"])["name"]
        is_cs = lang == "cs" or (lang != "en" and looks_czech(query))

        with rag_admission():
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
                        f"data: {json.dumps({'phase': 'filtering', 'scored': 0, 'candidates': cand_count, 'model': selected_reranker_name})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

                    prefiller = PipelinedPrefiller(is_cs=is_cs, max_keep=rag_chunks, history=history) if prewarm else None
                    if prefiller is not None:
                        prefiller.start()
                    with RERANK_LOCK:
                        prewarm_notified = False

                        def on_rerank_prog(done_n: int, tot_n: int, cid_i=None, sc_i=None, kept_i=None) -> None:
                            nonlocal prewarm_notified
                            try:
                                payload = {'phase': 'filtering', 'scored': done_n, 'candidates': tot_n, 'model': selected_reranker_name}
                                if cid_i is not None and sc_i is not None:
                                    payload['chunk_id'] = cid_i
                                    payload['score'] = round(float(sc_i), 4)
                                    payload['kept'] = bool(kept_i)
                                if prewarm_t is not None and not prewarm_t.is_alive() and not prewarm_notified:
                                    prewarm_notified = True
                                    payload['prewarm_done'] = True
                                    payload['overlap_saved_ms'] = round(float(prewarm_res.get('ms', 0.0)), 1)
                                self.wfile.write(
                                    f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                                )
                                self.wfile.flush()
                            except Exception:
                                pass

                        kept, filter_ms, cand_count, filter_scores, filter_model = filter_chunks_with_reranker(
                            query,
                            chunks,
                            max_keep=rag_chunks,
                            lang=lang,
                            reranker_key=reranker_key,
                            progress_cb=on_rerank_prog,
                            on_pass_cb=prefiller.push if prefiller is not None else None,
                        )
                    overlap_saved_ms = 0.0
                    if prefiller is not None:
                        overlap_saved_ms = round(min(filter_ms, prefiller.stop()), 1)
                    self.wfile.write(
                        f"data: {json.dumps({'phase': 'filtered', 'candidates': cand_count, 'kept': len(kept), 'kept_ids': [c.get('id') for c in kept], 'filter_scores': filter_scores, 'filter_ms': filter_ms, 'overlap_saved_ms': overlap_saved_ms, 'model': filter_model})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()
                else:
                    kept = chunks[:rag_chunks]
                    self.wfile.write(
                        f"data: {json.dumps({'phase': 'filtered', 'candidates': len(kept), 'kept': len(kept), 'kept_ids': [c.get('id') for c in kept], 'filter_scores': {}, 'filter_ms': 0, 'model': None})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

                if not kept and not history:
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

                use_pipelined = use_llm_filter and len(chunks) > 1 and prewarm
                if history:
                    messages, new_chunk_ids, reused_chunk_ids = build_chat_messages(
                        history, query, kept, max_chunks=len(kept), lang=lang, merge=not use_pipelined
                    )
                else:
                    messages = build_rag_messages(query, kept, max_chunks=len(kept), lang=lang, merge=not use_pipelined)
                    new_chunk_ids = [int(c["id"]) for c in kept if c.get("id") is not None]
                    reused_chunk_ids = []
                if new_chunk_ids or reused_chunk_ids:
                    self.wfile.write(
                        f"data: {json.dumps({'phase': 'chat_chunks', 'new_chunk_ids': new_chunk_ids, 'reused_chunk_ids': reused_chunk_ids})}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()
                llm_req_body = json.dumps(
                    {
                        "messages": messages,
                        "max_tokens": max_tokens + 80,
                        "temperature": 0.25,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.05,
                        "cache_prompt": True,
                        "id_slot": 0,
                        "stream": True,
                        "return_progress": True,
                        "chat_template_kwargs": {"enable_thinking": True},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{LLM_URL}/v1/chat/completions",
                    data=llm_req_body,
                    headers={"Content-Type": "application/json"},
                )

                with LLM_EXEC_LOCK:
                    try:
                        upstream = urllib.request.urlopen(req, timeout=180)
                    except Exception as e:
                        self.wfile.write(f"data: {json.dumps({'error': f'LLM offline: {e}'})}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        return

                    reasoning_tokens = 0
                    with upstream:
                        for raw_line in upstream:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                                self.wfile.write(f"data: {json.dumps({'done': True, 'llm_ms': elapsed})}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                break
                            try:
                                chunk_obj = json.loads(data_str)
                                pp = chunk_obj.get("prompt_progress")
                                if isinstance(pp, dict) and pp.get("total", 0) > 0:
                                    tot = int(pp["total"])
                                    proc = int(pp.get("processed", 0))
                                    pct = min(100, max(0, int(round((proc / tot) * 100))))
                                    self.wfile.write(
                                        f"data: {json.dumps({'phase': 'reading', 'processed': proc, 'total': tot, 'pct': pct})}\n\n".encode("utf-8")
                                    )
                                    self.wfile.flush()
                                delta = chunk_obj.get("choices", [{}])[0].get("delta", {})
                                rc = delta.get("reasoning_content")
                                if rc:
                                    reasoning_tokens += 1
                                    self.wfile.write(f"data: {json.dumps({'phase': 'thinking', 'tokens': reasoning_tokens, 'token': rc})}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                token = delta.get("content")
                                if token:
                                    self.wfile.write(f"data: {json.dumps({'token': token})}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                            except json.JSONDecodeError:
                                continue
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_search(self, body: dict) -> None:
        assert POOL is not None
        mode = body.get("mode", "chunk")
        metric = body.get("metric", "ip")
        k = min(max(int(body.get("k", 8)), 4), 1000)
        ef_search = min(max(int(body.get("ef_search", 64)), 10), 200)
        categories = body.get("categories") or body.get("types") or None
        src_filter = body.get("src") or None
        exclude_same_title = bool(body.get("exclude_same_title", False))
        exclude_same_src = bool(body.get("exclude_same_src", False))

        lang = "cs"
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
                meta = get_chunk_payload(cid)
                if not meta:
                    raise ValueError(f"Chunk #{cid} not found")
                query_chunk = meta
                pca = meta.get("pca") or [0.0, 0.0]
                query_pos = [round(float(pca[0]), 4), round(float(pca[1]), 4)]
                query_chunk_id = cid
                if not body.get("include_self", False):
                    exclude_ids = [cid]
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
                lang=lang,
            )

        self.send_json(
            {
                "mode": mode,
                "lang": lang,
                "model": f"embeddinggemma_2_{lang}",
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
    load_binary_stores()
    atexit.register(stop_managed_llm)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    if LLM_MANAGED:
        threading.Thread(
            target=lambda: start_managed_llm(
                ACTIVE_LLM_CFG["model"],
                mtp=bool(ACTIVE_LLM_CFG["mtp"]),
                mtp_n=int(ACTIVE_LLM_CFG["mtp_n"]),
            ),
            daemon=True,
        ).start()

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
        stop_managed_llm()
        server.server_close()
        POOL.close()


if __name__ == "__main__":
    main()
