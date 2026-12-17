#!/usr/bin/env python3
"""
Ingest real_chunks/ (ancap, anag, articles, yt) using Czech embeddings only:
  - PostgreSQL `chunks` table stores ONLY (id, category, pca_x, pca_y, embedding halfvec(768))
  - Binary payload store `real_chunks/payloads.bin` + `real_chunks/payloads_idx.npy` for O(1) pread lookup
  - Binary map file `real_chunks/map_points.bin` (<iffI per point = 16 bytes/point)
  - Full books & articles index still loaded into PostgreSQL (`book_sections`, `articles`)

Usage:
    python3 ingest.py
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import psycopg


SOURCES = [
    ("ancap", "book", "ancap", 0),
    ("anag", "book", "anag", 1),
    ("article", "article", "articles", 2),
    ("yt", "yt", "yt", 3),
]


def compute_pca_2d(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute exact 2D PCA coordinates scaled to [-1, 1] and return projection basis."""
    x = mat.astype(np.float64, copy=False)
    mean = x.mean(axis=0)
    dim = x.shape[1]
    cov = np.zeros((dim, dim), dtype=np.float64)
    step = 10000
    for i in range(0, x.shape[0], step):
        xc = x[i : i + step] - mean
        cov += xc.T @ xc
    eigvals, eigvecs = np.linalg.eigh(cov)
    top2 = eigvecs[:, -2:][:, ::-1]

    px = np.empty(x.shape[0], dtype=np.float64)
    py = np.empty(x.shape[0], dtype=np.float64)
    for i in range(0, x.shape[0], step):
        xc = x[i : i + step] - mean
        proj = xc @ top2
        px[i : i + step] = proj[:, 0]
        py[i : i + step] = proj[:, 1]

    total_var = float(np.sum(np.maximum(eigvals, 0.0))) or 1.0
    var_ratio = [
        round(float(max(eigvals[-1], 0.0) / total_var), 4),
        round(float(max(eigvals[-2], 0.0) / total_var), 4),
    ]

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
    return "[" + ",".join(f"{v:.6g}" for v in arr.tolist()) + "]"


def load_source_cs(real_dir: Path, category: str, ctype: str, stem: str, cat_idx: int) -> tuple[list[dict], np.ndarray]:
    json_path = real_dir / f"{stem}.json"
    cs_path = real_dir / f"{stem}_cs_embeddings.npz"

    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    cs_npz = np.load(cs_path)
    cs_ids = cs_npz["chunk_ids"].tolist()
    cs_vecs = cs_npz["embeddings"].astype(np.float32, copy=False)

    if len(records) != len(cs_ids):
        sys.exit(f"Length mismatch in {stem}: json={len(records)}, cs={len(cs_ids)}")

    rec_ids = [str(r.get("chunk_id", "")) for r in records]
    if cs_ids != rec_ids:
        if set(cs_ids) == set(rec_ids):
            cs_map = {str(cid): idx for idx, cid in enumerate(cs_ids)}
            cs_vecs = np.vstack([cs_vecs[cs_map[cid]] for cid in rec_ids])
        else:
            print(f"  Note: {stem} chunk_ids renamed ({cs_ids[0]} -> {rec_ids[0]}), using 1:1 positional alignment.", flush=True)

    norms = np.linalg.norm(cs_vecs, axis=1, keepdims=True)
    cs_vecs = cs_vecs / np.maximum(norms, 1e-12)

    for r in records:
        r["_category"] = category
        r["_ctype"] = ctype
        r["_cat_idx"] = cat_idx

    print(f"  Loaded {stem}: {len(records):,} chunks | cs={cs_vecs.shape}", flush=True)
    return records, cs_vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Czech real_chunks into lean PostgreSQL + binary payload store")
    parser.add_argument("--db", default="vectordb")
    parser.add_argument("--dsn", default=None)
    parser.add_argument("--real-dir", default="real_chunks", help="Input directory containing *.json and *_cs_embeddings.npz")
    parser.add_argument("--out-dir", default="real_chunks", help="Output directory for payloads.bin, payloads_idx.npy, map_points.bin, map_titles.json")
    parser.add_argument("--ancap", default="texts/ancap_full.json")
    parser.add_argument("--anag", default="texts/anag_full.json")
    parser.add_argument("--arts", default="texts/arts_full.json")
    parser.add_argument("--recompute", action="store_true", help="Force recomputing PCA and binary stores even if prebuilt files exist")
    args = parser.parse_args()

    t0 = time.perf_counter()
    real_dir = Path(args.real_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prebuilt_files = (
        "embeddings_f16.npy",
        "manifest.json",
        "map_points.bin",
        "map_titles.json",
        "payloads.bin",
        "payloads_idx.npy",
        "pca_basis.json",
    )
    use_prebuilt = (not args.recompute) and all((real_dir / f).is_file() for f in prebuilt_files)
    cat_names = [s[0] for s in SOURCES]

    if use_prebuilt:
        print(f"Using prebuilt bundle from {real_dir}/ (skipping PCA & binary rebuild)...", flush=True)
        manifest = json.loads((real_dir / "manifest.json").read_text(encoding="utf-8"))
        n_manifest = int(manifest["total"])
        vecs_cs = np.load(real_dir / "embeddings_f16.npy", mmap_mode="r")
        idx_arr = np.load(real_dir / "payloads_idx.npy", mmap_mode="r")
        pts = np.fromfile(
            real_dir / "map_points.bin",
            dtype=np.dtype([("id", "<i4"), ("x", "<f4"), ("y", "<f4"), ("cat", "<u4")]),
        )
        titles_meta = json.loads((real_dir / "map_titles.json").read_text(encoding="utf-8"))
        n = int(len(pts))
        dim = int(vecs_cs.shape[1])
        assert n == n_manifest, f"Mismatch between map_points ({n}) and manifest ({n_manifest})"
        assert vecs_cs.shape == (n, dim) and vecs_cs.dtype == np.float16, f"Bad embeddings shape/dtype: {vecs_cs.shape} {vecs_cs.dtype}"
        assert idx_arr.shape == (n, 2), f"Bad payloads_idx shape: {idx_arr.shape}"
        assert len(titles_meta.get("idx", [])) == n, f"Bad map_titles idx len: {len(titles_meta.get('idx', []))}"

        pca_x = pts["x"]
        pca_y = pts["y"]
        chunk_cats = [cat_names[int(c)] for c in pts["cat"]]
        raw_basis = json.loads((real_dir / "pca_basis.json").read_text(encoding="utf-8"))
        if "components" in raw_basis and "pc1" not in raw_basis:
            basis_cs = {
                "mean": raw_basis["mean"],
                "pc1": raw_basis["components"][0],
                "pc2": raw_basis["components"][1],
                "min_x": float(raw_basis["min_xy"][0]),
                "max_x": float(raw_basis["max_xy"][0]),
                "min_y": float(raw_basis["min_xy"][1]),
                "max_y": float(raw_basis["max_xy"][1]),
                "var": raw_basis.get("var", [0.0, 0.0]),
            }
        else:
            basis_cs = raw_basis
        if out_dir.resolve() != real_dir.resolve():
            import shutil
            for f in prebuilt_files:
                shutil.copy2(real_dir / f, out_dir / f)
        print(f"Validated prebuilt bundle: {n:,} chunks | dim={dim}", flush=True)
    else:
        all_records: list[dict] = []
        cs_list: list[np.ndarray] = []
        print(f"Loading Czech sources from {real_dir}/...", flush=True)
        for category, ctype, stem, cat_idx in SOURCES:
            recs, vcs = load_source_cs(real_dir, category, ctype, stem, cat_idx)
            all_records.extend(recs)
            cs_list.append(vcs)

        vecs_cs = np.vstack(cs_list)
        del cs_list
        n = len(all_records)
        dim = int(vecs_cs.shape[1])
        chunk_cats = [c["_category"] for c in all_records]
        print(f"Total chunks: {n:,} | dim={dim}", flush=True)

        print("Computing 2D PCA projection (CS)...", flush=True)
        pca_x, pca_y, basis_cs = compute_pca_2d(vecs_cs)
        print(f"  CS PCA variance: PC1={basis_cs['var'][0]*100:.1f}%, PC2={basis_cs['var'][1]*100:.1f}%", flush=True)

        # 1. Write binary payload store + offset index + binary map points + deduplicated map titles
        print("Writing binary payload store (payloads.bin + payloads_idx.npy + map_points.bin + map_titles.json)...", flush=True)
        t_bin = time.perf_counter()
        payload_path = out_dir / "payloads.bin"
        idx_path = out_dir / "payloads_idx.npy"
        map_bin_path = out_dir / "map_points.bin"
        map_titles_path = out_dir / "map_titles.json"

        offsets = np.empty((n, 2), dtype=np.uint64)
        titles_map: dict[tuple[str, str], int] = {}
        title_idx_list: list[int] = []
        cat_offsets: dict[str, int] = {}
        pos = 0
        with payload_path.open("wb") as pf, map_bin_path.open("wb") as mf:
            for i, c in enumerate(all_records):
                cat = c["_category"]
                if cat not in cat_offsets:
                    cat_offsets[cat] = i
                ctype = c["_ctype"]
                cat_idx = c["_cat_idx"]
                src = str(c.get("source", "") or c.get("url", "") or c.get("src", "") or cat)
                t_sec = c.get("time")
                t_sec_int = int(t_sec) if isinstance(t_sec, (int, float)) else None
                tcs = str(c.get("title_cs", "") or "")
                ten = str(c.get("title_en", "") or "")
                tkey = (tcs, ten)
                if tkey not in titles_map:
                    titles_map[tkey] = len(titles_map)
                title_idx_list.append(titles_map[tkey])
                rec = {
                    "id": i,
                    "chunk_id": str(c.get("chunk_id", f"C{i:05d}")),
                    "category": cat,
                    "type": ctype,
                    "src": src,
                    "date": str(c.get("date", "") or ""),
                    "time_sec": t_sec_int,
                    "title_cs": tcs,
                    "subtitle_cs": str(c.get("subtitle_cs", "") or ""),
                    "text_cs": str(c.get("text_cs", "") or ""),
                    "q_cs": str(c.get("q_cs", "") or ""),
                    "title_en": ten,
                    "subtitle_en": str(c.get("subtitle_en", "") or ""),
                    "text_en": str(c.get("text_en", "") or ""),
                    "q_en": str(c.get("q_en", "") or ""),
                    "pca": [round(float(pca_x[i]), 5), round(float(pca_y[i]), 5)],
                }
                raw = json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                pf.write(raw)
                offsets[i, 0] = pos
                offsets[i, 1] = len(raw)
                pos += len(raw)

                # Binary map point: <iffI (int32 id, float32 x, float32 y, uint32 cat_idx) = 16 bytes
                mf.write(struct.pack("<iffI", i, float(pca_x[i]), float(pca_y[i]), cat_idx))

        np.save(idx_path, offsets)
        titles_table = [[k[0], k[1]] for k in titles_map.keys()]
        map_titles_path.write_text(
            json.dumps({"titles": titles_table, "idx": title_idx_list, "cat_offsets": cat_offsets}, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        print(
            f"  Wrote payloads.bin ({pos / 1e6:.1f} MB) + payloads_idx.npy + map_points.bin ({n * 16 / 1e6:.2f} MB) in {time.perf_counter() - t_bin:.2f}s",
            flush=True,
        )

    has_books = Path(args.ancap).is_file() and Path(args.anag).is_file()
    has_arts = Path(args.arts).is_file()
    ancap_sections = json.loads(Path(args.ancap).read_text(encoding="utf-8")) if has_books else []
    anag_sections = json.loads(Path(args.anag).read_text(encoding="utf-8")) if has_books else []
    arts_all = json.loads(Path(args.arts).read_text(encoding="utf-8")) if has_arts else []

    dsn = args.dsn or f"dbname={args.db}"
    print(f"Connecting to PostgreSQL ({dsn})...", flush=True)

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("DROP TABLE IF EXISTS chunks;")
            if has_books:
                cur.execute("DROP TABLE IF EXISTS book_sections;")
            if has_arts:
                cur.execute("DROP TABLE IF EXISTS articles;")
            cur.execute("DROP TABLE IF EXISTS db_meta;")

            # Lean vector-only table in PostgreSQL (zero text bloat)
            cur.execute(
                f"""
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    category TEXT NOT NULL,
                    pca_x REAL NOT NULL,
                    pca_y REAL NOT NULL,
                    embedding halfvec({dim}) NOT NULL
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS book_sections (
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
                CREATE TABLE IF NOT EXISTS articles (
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

            print("Bulk-loading lean vectors via COPY...", flush=True)
            t_copy = time.perf_counter()
            with cur.copy(
                "COPY chunks (id, category, pca_x, pca_y, embedding) FROM STDIN"
            ) as copy:
                for i in range(n):
                    copy.write_row(
                        (
                            i,
                            chunk_cats[i],
                            float(pca_x[i]),
                            float(pca_y[i]),
                            format_vec(vecs_cs[i]),
                        )
                    )
                    if (i + 1) % 25000 == 0:
                        print(f"  Copied {i + 1:,}/{n:,}...", flush=True)
            print(f"Copied {n:,} vectors in {time.perf_counter() - t_copy:.2f}s", flush=True)

            if has_books:
                print("Loading full books...", flush=True)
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
            else:
                print("Preserving existing book_sections table (texts/ not found).", flush=True)

            if has_arts:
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
            else:
                print("Preserving existing articles table (texts/ not found).", flush=True)

            print("Creating B-tree + single CS halfvec HNSW index...", flush=True)
            t_idx = time.perf_counter()
            cur.execute("SET maintenance_work_mem = '1GB';")
            cur.execute("CREATE INDEX idx_chunks_category ON chunks (category);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_book_sections_lookup ON book_sections (book_slug, title_cs, subtitle_cs);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_articles_date ON articles (date DESC);")
            cur.execute(
                """
                CREATE INDEX idx_chunks_emb_hnsw
                ON chunks USING hnsw (embedding halfvec_ip_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )
            print(f"Indexes built in {time.perf_counter() - t_idx:.2f}s", flush=True)

            meta_payload = {
                "models": {
                    "embeddinggemma_2": {
                        "column": "embedding",
                        "lang": "cs",
                        "dim": dim,
                        "pca_var": basis_cs["var"],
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
                (json.dumps({"cs": basis_cs}),),
            )
            cur.execute("ANALYZE chunks;")
            cur.execute("ANALYZE book_sections;")
            cur.execute("ANALYZE articles;")

        conn.commit()

    print(f"Done! Total ingestion time: {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
