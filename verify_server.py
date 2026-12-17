#!/usr/bin/env python3
"""
Verification suite for Ask URZA(bot) (server.py + index.html).

Checks 4 layers:
  1. Static & DOM integrity (AST syntax, HTML getElementById wiring)
  2. Unit & property invariants (PCA bounds, pgvector roundtrip, rate limiter,
     concurrency/slot-leak safety, reranker batching, LRU embed cache, SSRF guard)
  3. Live HTTP API & security contract tests against http://127.0.0.1:8000
  4. Optional live RAG SSE state-machine test (--with-rag)

Usage:
  python3 verify_server.py              # Layers 1-3 (~2s)
  python3 verify_server.py --with-rag   # Layers 1-4 (includes full LLM stream)
  python3 verify_server.py --unit-only  # Layers 1-2 only (no running server needed)
"""

import argparse
import ast
import concurrent.futures
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, name: str, fn) -> None:
        t0 = time.perf_counter()
        try:
            fn()
            ms = (time.perf_counter() - t0) * 1000.0
            self.passed += 1
            print(f"  [PASS] {name} ({ms:.1f}ms)")
        except Exception as e:
            ms = (time.perf_counter() - t0) * 1000.0
            self.failed += 1
            msg = f"{name}: {type(e).__name__}: {e}"
            self.failures.append(msg)
            print(f"  [FAIL] {msg} ({ms:.1f}ms)")


def http_req(
    base: str,
    path: str,
    method: str = "GET",
    json_body: dict | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as e:
        hdrs = {k.lower(): v for k, v in e.headers.items()}
        return e.code, hdrs, e.read()


# ---------- Layer 1: Static & DOM Integrity ----------

def test_python_ast_compile() -> None:
    for fname in ("server.py", "ingest.py", "embed_chunks.py", "maintenance_server.py"):
        p = ROOT / fname
        if p.exists():
            ast.parse(p.read_text(encoding="utf-8"), filename=fname)


def test_index_html_dom_wiring() -> None:
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    refs = set(re.findall(r'getElementById\("([^"]+)"\)', html))
    missing = sorted(refs - ids)
    assert not missing, f"Missing DOM IDs referenced in JS: {missing}"
    assert html.count("<script>") == html.count("</script>"), "Unbalanced <script> tags"


# ---------- Layer 2: Invariant & Property Tests ----------

def test_pgvector_roundtrip_invariant() -> None:
    rng = np.random.default_rng(42)
    for vec in [
        np.zeros(16, dtype=np.float32),
        rng.normal(size=768).astype(np.float32),
        np.array([-1e-6, 0.0, 1.0, -3.1415927], dtype=np.float32),
    ]:
        s = server.to_pgvector(vec)
        assert s.startswith("[") and s.endswith("]")
        out = server.parse_pgvector(s)
        assert out.shape == vec.shape
        assert np.allclose(vec, out, atol=1e-5, rtol=1e-5)


def test_pca_projection_bounds_invariant() -> None:
    orig = server.PCA_BASIS
    try:
        dim = 8
        server.PCA_BASIS = {
            "cs": {
                "mean": np.zeros(dim, dtype=np.float64),
                "pc1": np.array([1.0] + [0.0] * (dim - 1), dtype=np.float64),
                "pc2": np.array([0.0, 1.0] + [0.0] * (dim - 2), dtype=np.float64),
                "min_x": -1.0,
                "max_x": 1.0,
                "min_y": -1.0,
                "max_y": 1.0,
                "var": [0.5, 0.3],
            }
        }
        rng = np.random.default_rng(7)
        for v in [
            np.zeros(dim, dtype=np.float32),
            np.full(dim, 1e6, dtype=np.float32),
            np.full(dim, -1e6, dtype=np.float32),
            *(rng.normal(scale=10.0, size=dim).astype(np.float32) for _ in range(50)),
        ]:
            pt = server.project_vector_2d(v, lang="cs")
            assert pt is not None and len(pt) == 2
            assert all(math.isfinite(c) and -1.35 <= c <= 1.35 for c in pt), f"Out of bounds: {pt}"
    finally:
        server.PCA_BASIS = orig


def test_rate_limiter_invariant() -> None:
    ip = f"verify-test-{time.monotonic()}"
    limit, _ = server.RATE_LIMITS["rag"]
    try:
        for _ in range(limit):
            server.check_rate_limit(ip, "rag")
        threw = False
        try:
            server.check_rate_limit(ip, "rag")
        except server.RateLimitError:
            threw = True
        assert threw, "Expected RateLimitError after exceeding limit"
        # Different bucket for same IP must remain unaffected
        server.check_rate_limit(ip, "search")
    finally:
        with server.RATE_LOCK:
            server.RATE_BUCKETS.pop((ip, "rag"), None)
            server.RATE_BUCKETS.pop((ip, "search"), None)


def test_rag_admission_concurrency_and_exception_safety() -> None:
    max_seen = 0
    lock = threading.Lock()
    rejected = 0

    def worker(i: int) -> None:
        nonlocal max_seen, rejected
        try:
            with server.rag_admission():
                with lock:
                    max_seen = max(max_seen, server.LLM_INFLIGHT)
                time.sleep(0.03)
                if i % 2 == 0:
                    raise ValueError("simulated failure")
        except server.RateLimitError:
            with lock:
                rejected += 1
        except ValueError:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(worker, range(10)))

    assert max_seen <= server.MAX_LLM_INFLIGHT, f"Exceeded MAX_LLM_INFLIGHT: {max_seen}"
    assert rejected > 0, "Expected excess concurrent requests to be rejected"
    assert server.LLM_INFLIGHT == 0, f"Slot leak detected: LLM_INFLIGHT={server.LLM_INFLIGHT}"


def test_reranker_batching_index_alignment_and_progress() -> None:
    for n in (1, 3, 4, 5, 13):
        chunks = [{"id": i + 100, "text_cs": f"chunk {i}", "text_en": f"chunk {i}"} for i in range(n)]
        # Assign deterministic scores so highest index gets highest score
        score_lookup = {f"chunk {i}": (i + 1) / float(n) for i in range(n)}
        prog_events: list[tuple[int, int]] = []

        def fake_urlopen(req, timeout=60):
            payload = json.loads(req.data.decode("utf-8"))
            docs = payload["documents"]
            results = [{"index": j, "relevance_score": score_lookup[d]} for j, d in enumerate(docs)]
            resp_bytes = json.dumps({"results": results}).encode("utf-8")

            class _Resp:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self): return resp_bytes

            return _Resp()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            kept, _, cand_n, scores_by_id, _ = server.filter_chunks_with_reranker(
                "test query",
                chunks,
                max_keep=None,
                lang="cs",
                threshold=0.10,
                top1_ratio=0.40,
                progress_cb=lambda done, tot: prog_events.append((done, tot)),
            )

        assert cand_n == n
        if n > 1:
            # Verify exact score alignment per chunk ID
            for i in range(n):
                got = scores_by_id[str(i + 100)]
                exp = round((i + 1) / float(n), 4)
                assert abs(got - exp) < 1e-4, f"Score mismatch at n={n}, i={i}: {got} vs {exp}"
            # Verify all kept chunks meet adaptive threshold
            eff_thresh = max(0.10, 1.0 * 0.40)
            kept_scores = [c["filter_score"] for c in kept]
            assert kept_scores and all(sc >= eff_thresh for sc in kept_scores), f"Kept below threshold: {kept_scores}"
            # Verify monotonic progress ending at n
            assert prog_events and prog_events[-1] == (n, n), f"Bad progress events: {prog_events}"
            assert all(prog_events[k][0] < prog_events[k + 1][0] for k in range(len(prog_events) - 1))

    # Verify progressive truncation fallback on HTTP 500
    long_chunks = [{"id": 1, "text_cs": "a" * 6000}, {"id": 2, "text_cs": "b" * 100}]
    seen_lens: list[int] = []

    def fake_500(req, timeout=60):
        docs = json.loads(req.data.decode("utf-8"))["documents"]
        seen_lens.append(max(len(d) for d in docs))
        if len(docs[0]) > 4400:
            raise urllib.error.HTTPError(req.full_url, 500, "too long", {}, None)
        body = json.dumps({"results": [{"index": j, "relevance_score": 0.9} for j in range(len(docs))]}).encode("utf-8")

        class _Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return body

        return _Resp()

    with mock.patch("urllib.request.urlopen", side_effect=fake_500):
        kept_fb, _, _, _, model_fb = server.filter_chunks_with_reranker("q", long_chunks, lang="cs")
    assert model_fb == server.RERANKERS["mmbert"]["name"]
    assert seen_lens == [6000, 5200, 4400], f"Unexpected fallback lengths: {seen_lens}"
    assert len(kept_fb) == 2


def test_embed_lru_cache_invariant() -> None:
    calls = 0

    def fake_urlopen(req, timeout=45):
        nonlocal calls
        calls += 1
        vec = [0.1] * server.MODEL_CFG["dim"]
        body = json.dumps({"data": [{"embedding": vec}]}).encode("utf-8")

        class _Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return body

        return _Resp()

    q = f"__verify_cache_{time.monotonic()}__"
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        v1, ms1 = server.embed_with_llama(q)
        v2, ms2 = server.embed_with_llama(q)

    assert calls == 1, f"Expected 1 upstream call, got {calls}"
    assert ms2 == 0.0, f"Expected 0.0ms cache hit, got {ms2}"
    assert np.allclose(v1, v2)
    assert len(server._EMBED_CACHE) <= server._EMBED_CACHE_MAX


def test_binary_payload_store_integrity() -> None:
    server.load_binary_stores()
    assert server.PAYLOAD_OFFSETS is not None, "payloads_idx.npy not loaded"
    assert server.MAP_BIN_RAW is not None, "map_points.bin not loaded"
    assert server.MAP_TITLES_RAW is not None, "map_titles.json not loaded"
    n = len(server.PAYLOAD_OFFSETS)
    assert n > 0 and server.MAP_POINT_COUNT == n, f"Count mismatch: idx={n}, map={server.MAP_POINT_COUNT}"
    titles_obj = json.loads(server.MAP_TITLES_RAW.decode("utf-8"))
    assert len(titles_obj["idx"]) == n, f"map_titles idx mismatch: {len(titles_obj['idx'])} vs {n}"
    first = server.get_chunk_payload(0)
    last = server.get_chunk_payload(n - 1)
    assert first is not None and first["id"] == 0 and "chunk_id" in first
    assert last is not None and last["id"] == n - 1 and "chunk_id" in last
    assert server.get_chunk_payload(-1) is None and server.get_chunk_payload(n) is None


# ---------- Layer 3: Live HTTP API & Security Contract Tests ----------

def test_live_static_and_security_headers(base: str) -> None:
    st, hdrs, body = http_req(base, "/")
    assert st == 200 and (b"Ask <span>URZA(bot)</span>" in body or b"Ask Urza" in body)
    assert hdrs.get("x-frame-options") == "DENY"
    assert hdrs.get("x-content-type-options") == "nosniff"
    assert hdrs.get("referrer-policy") == "strict-origin-when-cross-origin"

    st_h, _, _ = http_req(base, "/", method="HEAD")
    assert st_h == 200

    st_r, _, _ = http_req(base, "/robots.txt")
    assert st_r == 200


def test_live_path_traversal_blocked(base: str) -> None:
    for bad in ("/assets/../../etc/passwd", "/assets/%2e%2e/%2e%2e/etc/passwd"):
        st, _, _ = http_req(base, bad)
        assert st in (403, 404), f"Traversal path {bad} returned HTTP {st}"


def test_live_urza_proxy_ssrf_and_valid(base: str) -> None:
    bad_urls = [
        "",
        "http://127.0.0.1:8081/health",
        "http://localhost:8000/api/stats",
        "file:///etc/passwd",
        "https://evilurza.cz/",
        "https://urza.cz.attacker.com/",
        "https://urza.cz@attacker.com/",
        "javascript:alert(1)",
    ]
    for u in bad_urls:
        st, _, _ = http_req(base, f"/api/urza_proxy?url={urllib.parse.quote(u, safe='')}")
        assert st == 400, f"SSRF URL {u!r} was not rejected (HTTP {st})"

    good = "https://stoky.urza.cz/texty/prvni-skolni-den-2026-3699"
    st, hdrs, body = http_req(base, f"/api/urza_proxy?url={urllib.parse.quote(good, safe='')}")
    assert st == 200, f"Valid stoky.urza.cz proxy returned HTTP {st}"
    assert hdrs.get("x-frame-options") == "SAMEORIGIN"
    assert b"<base href=" in body


def test_live_read_endpoints(base: str) -> None:
    st, _, b = http_req(base, "/api/stats")
    assert st == 200
    stats = json.loads(b)
    assert stats["total_chunks"] > 0 and "backends" in stats

    st, hdrs, b = http_req(base, "/api/map")
    assert st == 200
    assert hdrs.get("content-type") == "application/octet-stream"
    assert len(b) == stats["total_chunks"] * 16, f"Expected {stats['total_chunks']*16} map bytes, got {len(b)}"

    st, _, b = http_req(base, "/api/map_titles")
    assert st == 200
    mt = json.loads(b)
    assert len(mt["idx"]) == stats["total_chunks"] and len(mt["titles"]) > 0

    st, _, b = http_req(base, "/api/books")
    assert st == 200 and len(json.loads(b)["books"]) >= 2

    st, _, b = http_req(base, "/api/books/ancap/section/0")
    assert st == 200 and json.loads(b).get("book_slug") == "ancap"

    st, _, b = http_req(base, "/api/articles?limit=5")
    assert st == 200 and len(json.loads(b)["items"]) > 0

    st, _, b = http_req(base, "/api/chunk/0")
    assert st == 200 and json.loads(b)["id"] == 0

    st, _, b = http_req(base, "/api/random?category=yt")
    assert st == 200
    yt_rand = json.loads(b)
    assert yt_rand["category"] == "yt" and "q_cs" in yt_rand and "time_sec" in yt_rand

    st, _, b = http_req(base, "/api/llm_models")
    assert st == 200 and "models" in json.loads(b)


def test_live_search_and_embed_contracts(base: str) -> None:
    # Chunk search with k=32 and category filter (including yt transcripts)
    for cat in ("ancap", "yt"):
        st, _, b = http_req(base, "/api/search", "POST", {"mode": "chunk", "chunk_id": 0, "k": 32, "categories": [cat]})
        assert st == 200
        res = json.loads(b)
        assert len(res["results"]) == 32
        assert all(r["category"] == cat for r in res["results"])

    # Validation errors
    st, _, _ = http_req(base, "/api/embed_search", "POST", {"query": ""})
    assert st == 400
    st, _, _ = http_req(base, "/api/embed_search", "POST", {"query": "x" * 401})
    assert st == 400

    # Embed search + cache hit invariant
    q = f"Co je anarchokapitalismus? {int(time.time())}"
    st1, _, b1 = http_req(base, "/api/embed_search", "POST", {"query": q, "k": 8})
    assert st1 == 200
    r1 = json.loads(b1)
    assert len(r1["results"]) == 8 and r1["embed_ms"] > 0

    st2, _, b2 = http_req(base, "/api/embed_search", "POST", {"query": q, "k": 16})
    assert st2 == 200
    r2 = json.loads(b2)
    assert len(r2["results"]) == 16 and r2["embed_ms"] == 0.0, f"Expected cache hit 0.0ms, got {r2['embed_ms']}"


# ---------- Layer 4: Live RAG SSE State-Machine Test ----------

def test_live_rag_stream_state_machine(base: str) -> None:
    st, _, b = http_req(base, "/api/embed_search", "POST", {"query": "Co je anarchokapitalismus?", "k": 8})
    assert st == 200
    chunks = json.loads(b)["results"]

    req = urllib.request.Request(
        f"{base}/api/rag_stream",
        data=json.dumps({"query": "Co je anarchokapitalismus?", "chunks": chunks, "lang": "cs", "max_tokens": 96}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    phases: list[str] = []
    rerank_scores: list[int] = []
    tokens = 0
    done = False
    with urllib.request.urlopen(req, timeout=90) as resp:
        assert resp.status == 200
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            assert "error" not in ev, f"RAG stream error: {ev['error']}"
            if "phase" in ev:
                phases.append(ev["phase"])
                if ev["phase"] == "filtering" and "scored" in ev:
                    rerank_scores.append(ev["scored"])
            if ev.get("token"):
                tokens += 1
            if ev.get("done") is True:
                done = True

    assert "filtering" in phases and "filtered" in phases, f"Missing filter phases: {phases}"
    assert rerank_scores == sorted(rerank_scores) and rerank_scores[-1] == 8, f"Bad rerank progress: {rerank_scores}"
    assert tokens > 0, "Expected non-empty streamed tokens"
    assert done, "Expected terminal done=true event"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Ask URZA(bot) server invariants and live API")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--unit-only", action="store_true")
    parser.add_argument("--with-rag", action="store_true")
    args = parser.parse_args()

    v = Verifier()

    print("=== Layer 1: Static & DOM Integrity ===")
    v.check("Python AST syntax check", test_python_ast_compile)
    v.check("index.html getElementById DOM wiring", test_index_html_dom_wiring)

    print("\n=== Layer 2: Invariant & Property Tests ===")
    v.check("pgvector encode/decode round-trip", test_pgvector_roundtrip_invariant)
    v.check("2D PCA projection bounds [-1.35, 1.35]", test_pca_projection_bounds_invariant)
    v.check("Rate limiter enforcement & bucket isolation", test_rate_limiter_invariant)
    v.check("RAG admission concurrency & zero slot leaks", test_rag_admission_concurrency_and_exception_safety)
    v.check("Reranker batch alignment & monotonic progress", test_reranker_batching_index_alignment_and_progress)
    v.check("Embedding LRU cache hit & size bound", test_embed_lru_cache_invariant)
    v.check("Binary payload store & map_titles integrity", test_binary_payload_store_integrity)

    if not args.unit_only:
        print(f"\n=== Layer 3: Live HTTP & Security Contracts ({args.base}) ===")
        v.check("Static routes & security headers", lambda: test_live_static_and_security_headers(args.base))
        v.check("Assets path traversal blocked", lambda: test_live_path_traversal_blocked(args.base))
        v.check("/api/urza_proxy SSRF guard & valid embed", lambda: test_live_urza_proxy_ssrf_and_valid(args.base))
        v.check("All GET API endpoints (/stats, /map, /map_titles, /books, /articles, /chunk, /random, /llm_models)", lambda: test_live_read_endpoints(args.base))
        v.check("Search K=32 (ancap & yt), input validation & embed cache hit", lambda: test_live_search_and_embed_contracts(args.base))

        if args.with_rag:
            print(f"\n=== Layer 4: Live RAG SSE State Machine ({args.base}) ===")
            v.check("RAG stream filtering -> filtered -> reading -> tokens -> done", lambda: test_live_rag_stream_state_machine(args.base))

    print(f"\nSummary: {v.passed} passed, {v.failed} failed.")
    if v.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
