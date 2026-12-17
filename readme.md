# Ancap Vectors (Urza RAG)

Local semantic search, 2D vector map, Library reader (books, articles, and YouTube transcripts), and streaming RAG assistant over Urza's Czech/English corpus (*Anarchokapitalismus*, *Anarchoagorismus*, *urza.cz* articles, and YouTube transcripts).

## Architecture & Ports

| Service | Address | Backing |
| :--- | :--- | :--- |
| Web UI & API | `0.0.0.0:8000` | `server.py` (or `maintenance_server.py` during maintenance) |
| Embeddings | `127.0.0.1:8081` | `llama-server --embeddings` (`embeddinggemma-2-Q8_0.gguf`, 768d, Vulkan GPU) |
| Chat LLM | `127.0.0.1:8082` | `llama-server` managed by `server.py` (default `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf`, switchable via `/api/llm_switch`) |
| Reranker | `127.0.0.1:8084` | `llama-server --reranking` (`multilingual-reranker-small-v1.2-Q8_0.gguf`, Vulkan GPU) |
| Vector DB | local socket | PostgreSQL (`vectordb`) + `pgvector` (`halfvec(768)` HNSW index) |

## Key Files

- `server.py` — `ThreadingHTTPServer` serving `index.html`, static `assets/`, and JSON/SSE APIs (`/api/stats`, `/api/map`, `/api/map_titles`, `/api/search`, `/api/embed_search`, `/api/rag`, `/api/rag_stream`, `/api/books`, `/api/articles`, `/api/transcripts`, `/api/transcript/<video_id>`, `/api/chunk/<id>`, `/api/random`, `/api/llm_models`, `/api/llm_switch`, `/api/urza_proxy`). Includes per-IP rate limiting, RAG admission control, and managed `llama-server` switching.
- `index.html` — Single-file frontend: streaming RAG chat with live stage timings, nearest chunk cards, 2D Canvas vector map, and Library modal (Books, Articles, and Transcripts with chapter sidebar + browser Back history support).
- `ingest.py` — Validates and bulk-loads the prebuilt `real_chunks/` bundle into PostgreSQL (`chunks` via `COPY` + HNSW index, `pca_basis` in `db_meta`, and optionally `texts/*.json` into `book_sections` / `articles` if present).
- `update_data.sh` — Zero-downtime update wrapper: puts `:8000` into maintenance mode, runs `ingest.py`, restarts the stack, and runs `verify_server.py`.
- `run_stack.sh` — Waits for PostgreSQL, launches `:8081` (embedder), `:8084` (reranker), and `server.py` (which manages `:8082`).
- `urza.sh` — Service CLI (`start | stop [msg] | restart [msg] | off | status | logs`). `stop` replaces `server.py` with `maintenance_server.py`.
- `maintenance_server.py` — HTTP 503 maintenance page on `:8000` reading `maintenance_status.txt`.
- `verify_server.py` — 3-layer test suite (Layer 1: AST & DOM ID wiring, Layer 2: invariants/caches/stores, Layer 3: live HTTP & security contracts).
- `ancap-vectors.service` — Systemd unit wrapping `run_stack.sh`.

## Data & Directories

- `real_chunks/` — Prebuilt bundle generated on PC and synced to server:
  - `embeddings_f16.npy` — Float16 L2-normalized `(N, 768)` vectors loaded into Postgres `halfvec(768)`
  - `manifest.json` — Category counts & total chunk count `N`
  - `map_points.bin` — Binary 2D points (`<iffI`: `id, x, y, cat_idx`), served gzipped on `/api/map`
  - `map_titles.json` — Interned CS/EN hover titles for `/api/map_titles`
  - `payloads.bin` + `payloads_idx.npy` — Concatenated compact JSON chunks + `uint64` `[offset, length]` index for O(1) `os.pread` hydration
  - `pca_basis.json` — `mean`, `pc1`, `pc2`, and bounds stored in `db_meta` to project live query dots onto the 2D map
- `texts/` — Library full texts:
  - `transcripts.bin` + `transcripts_idx.json` — Gzipped per-video transcript JSON blobs + index, read directly by `server.py` via `os.pread`
  - `ancap_full.json`, `anag_full.json`, `arts_full.json` — Full book/article sources (loaded into Postgres by `ingest.py` when refreshing books/articles)
- `models/` — Local GGUF weights for embedder, reranker, and chat LLMs
- `assets/` — Static UI icons/sprites
- `logs/` — Runtime log at `logs/urza_bot.log`

## Common Operations

- **Manage stack:** `./urza.sh status` | `./urza.sh start` | `./urza.sh stop "Reason"` | `./urza.sh restart` | `./urza.sh off`
- **Verify server:** `python3 verify_server.py`
- **Sync & update data from PC:**
  1. Sync prebuilt bundle (`real_chunks/`) and transcripts (`texts/transcripts.bin`, `texts/transcripts_idx.json`) via `rsync`.
  2. Run `./update_data.sh real_chunks` on the server.
