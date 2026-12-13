#!/usr/bin/env python3
"""
Embed chunks/to_embedd.json paired with chunks/all_chunks.json using
local EmbeddingGemma 2 Q4 llama-server (http://127.0.0.1:8081/v1/embeddings).

Outputs: chunks/embeddinggemma_2_vectors.npy  (shape: N x 768, float32, L2-normalized)
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np


def embed_batch(url: str, texts: list[str]) -> np.ndarray:
    payload = json.dumps({"input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    data = sorted(out["data"], key=lambda item: item.get("index", 0))
    vecs = []
    for item in data:
        v = np.asarray(item["embedding"], dtype=np.float32)
        if v.ndim > 1:
            v = v[0]
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            v = v / norm
        vecs.append(v)
    return np.vstack(vecs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed to_embedd.json using EmbeddingGemma 2")
    parser.add_argument("--to-embed", default="chunks/to_embedd.json")
    parser.add_argument("--all-chunks", default="chunks/all_chunks.json")
    parser.add_argument("--out", default="chunks/embeddinggemma_2_vectors.npy")
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-doc-prefix", action="store_true", help="Disable EmbeddingGemma document prefix")
    args = parser.parse_args()

    to_embed_path = Path(args.to_embed)
    all_chunks_path = Path(args.all_chunks)
    out_path = Path(args.out)

    with to_embed_path.open("r", encoding="utf-8") as f:
        to_embed = json.load(f)
    with all_chunks_path.open("r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    if len(to_embed) != len(all_chunks):
        sys.exit(f"Length mismatch: to_embed={len(to_embed)} vs all_chunks={len(all_chunks)}")

    ids_match = all(a["chunk_id"] == b["chunk_id"] for a, b in zip(to_embed, all_chunks))
    if not ids_match:
        sys.exit("chunk_id order mismatch between to_embedd.json and all_chunks.json")

    n = len(to_embed)
    print(f"Embedding {n:,} chunks via {args.url} (batch_size={args.batch_size})...", flush=True)

    # Check server health
    with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=5) as hr:
        if hr.status != 200:
            sys.exit(f"Embedding server not healthy: HTTP {hr.status}")

    t0 = time.perf_counter()
    all_vecs: list[np.ndarray] = []

    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch_texts = []
        for i in range(start, end):
            raw = str(to_embed[i].get("text_to_embedd", "")).strip()
            if args.no_doc_prefix:
                batch_texts.append(raw)
            else:
                title = str(all_chunks[i].get("title_cs", "")).strip() or "none"
                batch_texts.append(f"title: {title} | text: {raw}")

        try:
            vecs = embed_batch(args.url, batch_texts)
        except Exception:
            # Fallback to 1-by-1 if a batch hits context/batch limit
            vecs = np.vstack([embed_batch(args.url, [txt]) for txt in batch_texts])

        if not np.all(np.isfinite(vecs)):
            sys.exit(f"NaN/Inf detected in batch {start}..{end}")
        all_vecs.append(vecs)

        if end % 100 < args.batch_size or end == n:
            elapsed = time.perf_counter() - t0
            rate = end / max(elapsed, 0.01)
            eta = (n - end) / max(rate, 0.01)
            print(f"  {end:,}/{n:,} ({end*100/n:.1f}%) | {rate:.1f} chunks/s | ETA {eta:.0f}s", flush=True)

    mat = np.vstack(all_vecs).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, mat)
    total_s = time.perf_counter() - t0
    print(f"Saved {out_path} with shape {mat.shape} in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
