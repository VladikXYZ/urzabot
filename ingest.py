#!/usr/bin/env python3
"""
Ingest chunks/all_chunks.json + chunks/embeddinggemma_2_vectors.npy + full books & articles
into PostgreSQL + pgvector (EmbeddingGemma 2 only).

Usage:
    python3 ingest.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psycopg


def compute_pca_2d(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute exact 2D PCA coordinates scaled to [-1, 1] and return projection basis."""
    x = mat.astype(np.float64)
    mean = x.mean(axis=0)
    xc = x - mean
    cov = xc.T @ xc
    eigvals, eigvecs = np.linalg.eigh(cov)
    top2 = eigvecs[:, -2:][:, ::-1]
    proj = xc @ top2
    total_var = float(np.sum(np.maximum(eigvals, 0.0))) or 1.0
    var_ratio = [
        round(float(max(eigvals[-1], 0.0) / total_var), 4),
        round(float(max(eigvals[-2], 0.0) / total_var), 4),
    ]

    px = proj[:, 0]
    py = proj[:, 1]
    min_x, max_x = float(px.min()), float(px.max())
    min_y, max_y = float(py.min()), float(py.max())
    span_x = (max_x - min_x) or 1.0
    span_y = (max_y - min_y) or 1.0
    nx = (2.0 * (px - min_x) / span_x - 1.0).astype(np.float32)
    ny = (2.0 * (py - min_y) / span_y - 1.0).astype(np.float32)
    basis = {
        "var": var_ratio,
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "mean": [round(float(v), 6) for v in mean],
        "pc1": [round(float(v), 6) for v in top2[:, 0]],
        "pc2": [round(float(v), 6) for v in top2[:, 1]],
    }
    return nx, ny, basis


def format_vec(arr: np.ndarray) -> str:
    return "[" + ",".join(f"{v:.8g}" for v in arr.tolist()) + "]"


def classify_chunk(c: dict) -> tuple[str, str, str]:
    """Return (category, type, src) for a record in chunks/all_chunks.json."""
    cid = str(c.get("chunk_id", ""))
    if cid.startswith("AC"):
        return "ancap", "book", "ancap"
    if cid.startswith("AG"):
        return "anag", "book", "anag"
    url = str(c.get("url", "") or c.get("src", ""))
    return "article", "article", url


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Urza chunks, vectors, and full texts into PostgreSQL")
    parser.add_argument("--db", default="vectordb")
    parser.add_argument("--dsn", default=None)
    parser.add_argument("--chunks", default="chunks/all_chunks.json")
    parser.add_argument("--vectors", default="chunks/embeddinggemma_2_vectors.npy")
    parser.add_argument("--ancap", default="texts/ancap_full.json")
    parser.add_argument("--anag", default="texts/anag_full.json")
    parser.add_argument("--arts", default="texts/arts_full.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with Path(args.chunks).open("r", encoding="utf-8") as f:
        chunks = json.load(f)
    vecs_raw = np.load(args.vectors).astype(np.float64)
    raw_norms = np.linalg.norm(vecs_raw, axis=1, keepdims=True)
    vecs = (vecs_raw / np.maximum(raw_norms, 1e-12)).astype(np.float32)

    n = len(chunks)
    if vecs.shape[0] != n:
        sys.exit(f"Row mismatch: chunks={n}, vectors={vecs.shape}")
    dim = int(vecs.shape[1])
    print(f"Loaded {n:,} chunks | embeddinggemma_2: ({n}, {dim}) [float32 L2-normalized]", flush=True)

    norms = np.linalg.norm(vecs.astype(np.float64), axis=1).astype(np.float32)
    print("Computing 2D PCA projection...", flush=True)
    pca_x, pca_y, pca_basis = compute_pca_2d(vecs)
    print(
        f"  PCA explained variance: PC1={pca_basis['var'][0]*100:.1f}%, PC2={pca_basis['var'][1]*100:.1f}%",
        flush=True,
    )

    with Path(args.ancap).open("r", encoding="utf-8") as f:
        ancap_sections = json.load(f)
    with Path(args.anag).open("r", encoding="utf-8") as f:
        anag_sections = json.load(f)
    with Path(args.arts).open("r", encoding="utf-8") as f:
        arts_all = json.load(f)

    dsn = args.dsn or f"dbname={args.db}"
    print(f"Connecting to PostgreSQL ({dsn})...", flush=True)

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("DROP TABLE IF EXISTS chunks;")
            cur.execute("DROP TABLE IF EXISTS book_sections;")
            cur.execute("DROP TABLE IF EXISTS articles;")
            cur.execute("DROP TABLE IF EXISTS db_meta;")

            cur.execute(
                f"""
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    chunk_id TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    type TEXT NOT NULL,
                    src TEXT NOT NULL,
                    date TEXT NOT NULL,
                    title_cs TEXT NOT NULL,
                    subtitle_cs TEXT NOT NULL,
                    text_cs TEXT NOT NULL,
                    title_en TEXT NOT NULL,
                    subtitle_en TEXT NOT NULL,
                    text_en TEXT NOT NULL,
                    gemma_norm REAL NOT NULL,
                    pca_gemma_x REAL NOT NULL,
                    pca_gemma_y REAL NOT NULL,
                    embeddinggemma_2 vector({dim}) NOT NULL
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE book_sections (
                    id SERIAL PRIMARY KEY,
                    book_slug TEXT NOT NULL,
                    book_title_cs TEXT NOT NULL,
                    book_title_en TEXT NOT NULL,
                    section_order INTEGER NOT NULL,
                    title_cs TEXT NOT NULL,
                    title_en TEXT NOT NULL,
                    subtitle_cs TEXT NOT NULL,
                    subtitle_en TEXT NOT NULL,
                    text_cs TEXT NOT NULL,
                    text_en TEXT NOT NULL,
                    UNIQUE (book_slug, section_order)
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE articles (
                    id SERIAL PRIMARY KEY,
                    url TEXT NOT NULL,
                    title_cs TEXT NOT NULL,
                    title_en TEXT NOT NULL,
                    date TEXT NOT NULL,
                    legit BOOLEAN NOT NULL
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE db_meta (
                    key TEXT PRIMARY KEY,
                    value JSONB NOT NULL
                );
                """
            )

            print("Bulk-loading chunks via COPY...", flush=True)
            t_copy = time.perf_counter()
            with cur.copy(
                """
                COPY chunks (
                    id, chunk_id, category, type, src, date,
                    title_cs, subtitle_cs, text_cs,
                    title_en, subtitle_en, text_en,
                    gemma_norm, pca_gemma_x, pca_gemma_y,
                    embeddinggemma_2
                ) FROM STDIN
                """
            ) as copy:
                for i, c in enumerate(chunks):
                    category, ctype, src = classify_chunk(c)
                    copy.write_row(
                        (
                            i,
                            str(c.get("chunk_id", f"C{i:04d}")),
                            category,
                            ctype,
                            src,
                            str(c.get("date", "") or ""),
                            str(c.get("title_cs", "") or ""),
                            str(c.get("subtitle_cs", "") or ""),
                            str(c.get("text_cs", "") or ""),
                            str(c.get("title_en", "") or ""),
                            str(c.get("subtitle_en", "") or ""),
                            str(c.get("text_en", "") or ""),
                            float(norms[i]),
                            float(pca_x[i]),
                            float(pca_y[i]),
                            format_vec(vecs[i]),
                        )
                    )
            print(f"Copied {n:,} chunks in {time.perf_counter() - t_copy:.2f}s", flush=True)

            print("Loading full books (Anarchokapitalismus & Anarchoagorismus)...", flush=True)
            book_defs = [
                ("ancap", "Anarchokapitalismus", "Anarcho-capitalism", ancap_sections),
                ("anag", "Anarchoagorismus", "Anarcho-agorism", anag_sections),
            ]
            for slug, bcs, ben, sections in book_defs:
                for order, s in enumerate(sections):
                    cur.execute(
                        """
                        INSERT INTO book_sections (
                            book_slug, book_title_cs, book_title_en, section_order,
                            title_cs, title_en, subtitle_cs, subtitle_en, text_cs, text_en
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (
                            slug, bcs, ben, order,
                            str(s.get("title_cs", "") or ""),
                            str(s.get("title_en", "") or ""),
                            str(s.get("subtitle_cs", "") or ""),
                            str(s.get("subtitle_en", "") or ""),
                            str(s.get("text_cs", "") or ""),
                            str(s.get("text_en", "") or ""),
                        ),
                    )
            print(
                f"Loaded {len(ancap_sections)} ancap + {len(anag_sections)} anag sections.",
                flush=True,
            )

            print("Loading articles index...", flush=True)
            art_count = 0
            for a in arts_all:
                url = str(a.get("url", "") or "").strip()
                tcs = str(a.get("title_cs", "") or "").strip()
                if not url or not tcs:
                    continue
                cur.execute(
                    """
                    INSERT INTO articles (url, title_cs, title_en, date, legit)
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    (
                        url,
                        tcs,
                        str(a.get("title_en", "") or tcs),
                        str(a.get("date", "") or ""),
                        bool(a.get("legit", False)),
                    ),
                )
                art_count += 1
            print(f"Loaded {art_count:,} articles.", flush=True)

            print("Creating indexes (B-tree + pgvector HNSW float32 inner product)...", flush=True)
            t_idx = time.perf_counter()
            cur.execute("CREATE INDEX idx_chunks_category ON chunks (category);")
            cur.execute("CREATE INDEX idx_chunks_type ON chunks (type);")
            cur.execute("CREATE INDEX idx_chunks_src ON chunks (src);")
            cur.execute("CREATE INDEX idx_book_sections_lookup ON book_sections (book_slug, title_cs, subtitle_cs);")
            cur.execute("CREATE INDEX idx_articles_date ON articles (date DESC);")
            cur.execute(
                """
                CREATE INDEX idx_chunks_gemma_hnsw
                ON chunks USING hnsw (embeddinggemma_2 vector_ip_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )
            print(f"Indexes built in {time.perf_counter() - t_idx:.2f}s", flush=True)

            meta_payload = {
                "models": {
                    "embeddinggemma_2": {
                        "column": "embeddinggemma_2",
                        "dim": dim,
                        "pca_var": pca_basis["var"],
                    }
                },
                "row_count": n,
                "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            cur.execute(
                "INSERT INTO db_meta (key, value) VALUES ('dataset', %s::jsonb);",
                (json.dumps(meta_payload),),
            )
            cur.execute(
                "INSERT INTO db_meta (key, value) VALUES ('pca_basis', %s::jsonb);",
                (json.dumps({"embeddinggemma_2": pca_basis}),),
            )
            cur.execute("ANALYZE chunks;")
            cur.execute("ANALYZE book_sections;")
            cur.execute("ANALYZE articles;")

        conn.commit()

    print(f"Done! Total ingestion time: {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
