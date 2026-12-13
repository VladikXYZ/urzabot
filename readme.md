# Ancap Vectors (Urza RAG) — Agent Reference

Local semantic search, 2D PCA vector map, book/article reader, and RAG assistant over Urza's Czech/English corpus (*Anarchokapitalismus*, *Anag*, and articles).

## Architecture & Ports

| Service | Address | Backing |
| :--- | :--- | :--- |
| Web UI & API | `0.0.0.0:8000` | `server.py` (or `maintenance_server.py` during maintenance) |
| Embeddings | `127.0.0.1:8081` | `llama-server --embeddings` (`embeddinggemma-2-UD-Q4_K_XL.gguf`, 768d, Vulkan GPU) |
| Chat LLM | `127.0.0.1:8082` | `llama-server` (`gemma-4-E2B-it-Q4_K_M.gguf`, CPU 4 threads) |
| Reranker | `127.0.0.1:8083` | `llama-server --reranking` (`jina-reranker-v2-base-multilingual-Q8_0.gguf`, Vulkan GPU) |
| Vector DB | local socket | PostgreSQL (`vectordb`) + `pgvector` |

## Key Files

- `server.py` — `ThreadingHTTPServer` serving `index.html` and JSON/SSE APIs (`/api/stats`, `/api/map`, `/api/search`, `/api/embed_search`, `/api/rag`, `/api/rag_stream`, `/api/books`, `/api/articles`, `/api/chunk/<id>`, `/api/random`). Includes per-IP rate limiting and `MAX_LLM_INFLIGHT = 4`.
- `index.html` — Single-file frontend (2D vector map, semantic search, Urza RAG chat, bilingual CS/EN reader).
- `embed_chunks.py` — Batch-embeds `chunks/to_embedd.json` + `chunks/all_chunks.json` via `:8081` -> `chunks/embeddinggemma_2_vectors.npy`.
- `ingest.py` — Computes 2D PCA projection and bulk-loads `chunks/`, `embeddinggemma_2_vectors.npy`, and `texts/*.json` into PostgreSQL tables (`chunks`, `book_sections`, `articles`, `db_meta`).
- `run_stack.sh` — Waits for PostgreSQL, starts all 3 `llama-server` backends + `server.py`.
- `urza.sh` — Service CLI (`start | stop [msg] | restart [msg] | off | status | logs`). `stop` replaces `server.py` with `maintenance_server.py`.
- `maintenance_server.py` — HTTP 503 maintenance page on `:8000` reading `maintenance_status.txt`.
- `ancap-vectors.service` — Systemd unit wrapping `run_stack.sh`.

## Data & Directories

- `chunks/` — `all_chunks.json`, `to_embedd.json`, `embeddinggemma_2_vectors.npy` (plus `_f16.npy`).
- `texts/` — Full source texts: `ancap_full.json`, `anag_full.json`, `arts_full.json`.
- `models/` — GGUF weights (active stack uses `embeddinggemma-2`, `gemma-4-E2B-it`, `jina-reranker-v2`; remaining GGUFs are unused/experimental).
- `logs/` — Runtime log at `logs/urza_bot.log`.

## Common Operations

- **Manage stack:** `./urza.sh status` | `./urza.sh start` | `./urza.sh stop "Reason"` | `./urza.sh off`
- **Re-embed & re-ingest:** run `:8081` -> `python3 embed_chunks.py` -> `python3 ingest.py`
