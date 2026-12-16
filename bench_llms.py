#!/usr/bin/env python3
"""
Overnight multi-LLM RAG benchmark for <6B Apache 2.0 / MIT / Gemma models (EN + CS).
Automatically downloads missing Q4_K_M / UD-Q4_K_XL GGUFs into models/ before testing.
Uses --jinja, --seed 42, --reasoning-budget 0, temperature=0, --ctx-size 6144, pure CPU (-t 4 -ub 512 -fa on).
Results are saved incrementally after every run to logs/bench_llms_<timestamp>.{md,json}.

Usage:
  ./urza.sh off
  python3 -u bench_llms.py
  python3 -u bench_llms.py --download-only
"""

import argparse
import fcntl
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
import server  # noqa: E402

CHUNKS_PATH = ROOT_DIR / "chunks" / "all_chunks.json"
VECTORS_PATH = ROOT_DIR / "chunks" / "embeddinggemma_2_vectors.npy"
EMBED_MODEL_PATH = server.MODELS_DIR / "embeddinggemma-2-UD-Q4_K_XL.gguf"

# (filename, download_url_or_None_if_local, optional_mtp_draft_filename)
BENCH_MODELS: list[tuple[str, str | None, str | None]] = [
    # Google Gemma 4 (QAT)
    ("gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf", "https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF/resolve/main/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf", "mtp-gemma-4-E2B-it.gguf"),
    # Qwen 3.5
    ("Qwen3.5-4B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf", None),
    ("Qwen3.5-2B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf", None),
    ("Qwen3.5-0.8B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf", None),
    # Qwen 3
    ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf", None),
    ("Qwen3-1.7B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf", None),
    ("Qwen3-0.6B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf", None),
    # IBM Granite 4.2 & 4.0
    ("granite-4.2-3b-Q4_K_M.gguf", "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/main/granite-4.2-3b-Q4_K_M.gguf", None),
    ("granite-4.0-micro-Q4_K_M.gguf", "https://huggingface.co/unsloth/granite-4.0-micro-GGUF/resolve/main/granite-4.0-micro-Q4_K_M.gguf", None),
    ("granite-4.0-1b-Q4_K_M.gguf", "https://huggingface.co/unsloth/granite-4.0-1b-GGUF/resolve/main/granite-4.0-1b-Q4_K_M.gguf", None),
    ("granite-4.0-350m-Q4_K_M.gguf", "https://huggingface.co/unsloth/granite-4.0-350m-GGUF/resolve/main/granite-4.0-350m-Q4_K_M.gguf", None),
    # Microsoft Phi-4
    ("Phi-4-mini-instruct-Q4_K_M.gguf", "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q4_K_M.gguf", None),
    # Mistral Ministral 3
    ("Ministral-3-3B-Instruct-2512-Q4_K_M.gguf", "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf", None),
    # BSC Salamandra & UTTER EuroLLM
    ("salamandra-2b-instruct.Q4_K_M.gguf", "https://huggingface.co/mradermacher/salamandra-2b-instruct-GGUF/resolve/main/salamandra-2b-instruct.Q4_K_M.gguf", None),
    ("EuroLLM-1.7B-Instruct.Q4_K_M.gguf", "https://huggingface.co/mradermacher/EuroLLM-1.7B-Instruct-GGUF/resolve/main/EuroLLM-1.7B-Instruct.Q4_K_M.gguf", None),
    # NVIDIA Nemotron 3.5 Bolt
    ("Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf", "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/main/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf", None),
]

BENCH_QUERIES = [
    ("cs_drogy", "Měly by být drogy legální a proč?", "cs", ("drog", "legál", "legaliz", "marihuan", "prohibic")),
    ("cs_zdravi", "Jak by v anarchokapitalismu fungovalo zdravotnictví a školství?", "cs", ("zdravot", "škol", "nemocnic", "vzděl", "pojišt")),
    ("cs_dane", "Proč anarchokapitalismus považuje daně za krádež?", "cs", ("daň", "daně", "daní", "krádež", "násil")),
    ("cs_monopol", "Jak volný trh řeší přirozené monopoly bez státní regulace?", "cs", ("monopol", "konkuren", "regulac", "trh")),
    ("cs_soudy", "Jak by ve svobodné společnosti fungovaly soukromé soudy a policie?", "cs", ("soud", "polic", "právo", "bezpeč", "agentur")),
    ("cs_penize", "Proč anarchokapitalismus odmítá centrální banky a nekryté peníze?", "cs", ("bank", "peněz", "peníze", "zlato", "inflac", "měn")),
    ("cs_silnice", "Kdo by v bezstátní společnosti stavěl a udržoval silnice a infrastrukturu?", "cs", ("silnic", "dálnic", "infrastrukt", "soukrom", "mýtn")),
    ("cs_ekologie", "Jak soukromé vlastnictví řeší znečištění životního prostředí a tragédii obecní pastviny?", "cs", ("životn", "prostřed", "ekolog", "znečišt", "vlastnic")),
]


def ensure_downloaded(fname: str, url: str | None) -> Path:
    dest = server.MODELS_DIR / fname
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    if not url:
        raise FileNotFoundError(f"Missing model {dest} and no URL provided")
    print(f"[dl] Downloading {fname}...", flush=True)
    subprocess.run(["curl", "-fL", "-C", "-", "-o", str(dest), url], check=True)
    print(f"[dl] Ready: {fname} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
    return dest


def select_top4_chunks_vector(all_chunks: list[dict], queries: list[tuple[str, str, str, tuple[str, ...]]], embed_port: int = 18081) -> dict[str, list[dict]]:
    """Start EmbeddingGemma 2 temporarily, embed all queries, pick top 4 chunks via cosine similarity, then stop it."""
    if not EMBED_MODEL_PATH.exists() or not VECTORS_PATH.exists():
        raise FileNotFoundError("EmbeddingGemma 2 GGUF or vectors .npy not found")

    mat = np.load(VECTORS_PATH, mmap_mode="r")
    mat_norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat_norms = np.where(mat_norms == 0, 1.0, mat_norms)

    cmd = [
        "llama-server",
        "-m", str(EMBED_MODEL_PATH),
        "--embeddings",
        "--host", "127.0.0.1",
        "--port", str(embed_port),
        "-ngl", "99",
        "-c", "2048",
        "-ub", "2048",
        "--no-webui",
        "-lv", "1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(45):
            if proc.poll() is not None:
                raise RuntimeError(f"Embedder exited ({proc.returncode})")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{embed_port}/health", timeout=1.0).status == 200:
                    break
            except Exception:
                pass
            time.sleep(1.0)
        else:
            raise RuntimeError("Embedder health timeout")

        out: dict[str, list[dict]] = {}
        prefix = server.MODEL_CFG["default_prefix"]
        for qid, qtext, _, _ in queries:
            payload = json.dumps({"input": f"{prefix}{qtext}"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{embed_port}/v1/embeddings",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                vec = np.asarray(json.loads(resp.read().decode("utf-8"))["data"][0]["embedding"], dtype=np.float32)
            vnorm = float(np.linalg.norm(vec)) or 1.0
            sims = (mat @ (vec / vnorm)) / mat_norms[:, 0]
            top_idx = np.argsort(sims)[-4:][::-1]
            out[qid] = [all_chunks[int(i)] for i in top_idx]
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait()


def select_top4_chunks(all_chunks: list[dict], lang: str, keywords: tuple[str, ...]) -> list[dict]:
    field = "text_cs" if lang == "cs" else "text_en"
    title_field = "title_cs" if lang == "cs" else "title_en"
    scored: list[tuple[int, dict]] = []
    for c in all_chunks:
        txt = (str(c.get(field) or "") + " " + str(c.get(title_field) or "")).lower()
        score = sum(txt.count(k) for k in keywords)
        if score > 0:
            scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:4]]


def run_single_query(port: int, messages: list[dict], max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    timings: dict = {}
    parts: list[str] = []

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            tok = obj.get("choices", [{}])[0].get("delta", {}).get("content")
            if tok:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(tok)

    total_s = time.perf_counter() - t0
    if timings.get("predicted_n") is None and not parts:
        raise RuntimeError("Empty response / server disconnected mid-stream")
    return {
        "ttft_s": round(ttft, 2) if ttft is not None else None,
        "total_s": round(total_s, 2),
        "prompt_n": timings.get("prompt_n"),
        "pp_ts": timings.get("prompt_per_second"),
        "pred_n": timings.get("predicted_n"),
        "tg_ts": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_acc": timings.get("draft_n_accepted"),
        "answer": "".join(parts).strip(),
    }


def bench_model_variant(
    model_id: str,
    backend: str,
    mtp_draft: str | None,
    mtp_n: int | None,
    prepared_queries: list[tuple[str, list[dict]]],
    port: int,
    max_tokens: int,
) -> dict:
    mtp_tag = f" [MTP n={mtp_n}]" if (mtp_draft and mtp_n) else ""
    label = f"{model_id} ({backend.upper()}){mtp_tag}"
    is_gpu = backend == "gpu"
    cmd = [
        "llama-server",
        "-m", str(server.MODELS_DIR / model_id),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99" if is_gpu else "0",
        "-t", "4",
        "--ctx-size", "6144",
        "-ub", "512",
        "-fa", "on",
        "--jinja",
        "--seed", "42",
        "--reasoning-budget", "0",
        "--no-webui",
        "-lv", "1",
    ]
    if not is_gpu:
        cmd.extend(["--device", "none"])
    if mtp_draft and mtp_n:
        cmd.extend(
            [
                "--model-draft", str(server.MODELS_DIR / mtp_draft),
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(mtp_n),
                "-ngld", "99" if is_gpu else "0",
                "-np", "1",
            ]
        )
        if not is_gpu:
            cmd.extend(["--spec-draft-device", "none"])

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                return {"label": label, "model": model_id, "mtp_n": mtp_n, "error": f"exited ({proc.returncode})", "queries": []}
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0).status == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            return {"label": label, "model": model_id, "mtp_n": mtp_n, "error": "health timeout", "queries": []}

        # Warm up weights & shared Czech system-prompt KV prefix before timing queries
        try:
            sys_msg = next((m for m in prepared_queries[0][1] if m.get("role") == "system"), None)
            warm_msgs = ([sys_msg] if sys_msg else []) + [{"role": "user", "content": "Ahoj"}]
            run_single_query(port, warm_msgs, max_tokens=1)
        except Exception:
            pass

        q_results: list[dict] = []
        for qid, msgs in prepared_queries:
            try:
                r = run_single_query(port, msgs, max_tokens=max_tokens)
                r["qid"] = qid
                r["error"] = None
                q_results.append(r)
                print(
                    f"  [{label}] {qid}: in={r['prompt_n']} TTFT={r['ttft_s']}s total={r['total_s']}s "
                    f"pp={(r['pp_ts'] or 0):.1f} tg={(r['tg_ts'] or 0):.1f} tok={r['pred_n']} acc={r['draft_acc']}/{r['draft_n']}",
                    flush=True,
                )
            except Exception as qe:
                print(f"  [{label}] {qid}: QUERY ERROR {qe}", flush=True)
                q_results.append({"qid": qid, "ttft_s": None, "total_s": None, "pp_ts": None, "tg_ts": None, "pred_n": None, "draft_acc": None, "draft_n": None, "answer": "", "error": str(qe)[:120]})

        ok_q = [r for r in q_results if not r.get("error")]
        if not ok_q:
            return {"label": label, "model": model_id, "mtp_n": mtp_n, "error": "all queries failed", "queries": q_results}

        ttfts = [r["ttft_s"] for r in ok_q if r["ttft_s"] is not None]
        avg_ttft = round(sum(ttfts) / len(ttfts), 2) if ttfts else None
        avg_total = round(sum(r["total_s"] for r in ok_q) / len(ok_q), 2)
        avg_pp = round(sum(r["pp_ts"] or 0 for r in ok_q) / len(ok_q), 2)
        avg_tg = round(sum(r["tg_ts"] or 0 for r in ok_q) / len(ok_q), 2)
        avg_prompt = round(sum(r["prompt_n"] or 0 for r in ok_q) / len(ok_q), 1)
        avg_pred = round(sum(r["pred_n"] or 0 for r in ok_q) / len(ok_q), 1)
        norm_100_s = round(avg_ttft + (100.0 / avg_tg), 2) if (avg_ttft is not None and avg_tg > 0) else None
        tot_da = sum(r["draft_acc"] or 0 for r in ok_q)
        tot_dn = sum(r["draft_n"] or 0 for r in ok_q)
        return {
            "label": label,
            "model": model_id,
            "mtp_n": mtp_n,
            "avg_ttft_s": avg_ttft,
            "avg_total_s": avg_total,
            "norm_100_s": norm_100_s,
            "avg_prompt_n": avg_prompt,
            "avg_pred_n": avg_pred,
            "avg_pp_ts": avg_pp,
            "avg_tg_ts": avg_tg,
            "draft_acc": tot_da,
            "draft_n": tot_dn,
            "error": None if len(ok_q) == len(q_results) else f"{len(ok_q)}/{len(q_results)} ok",
            "queries": q_results,
        }
    except Exception as e:
        return {"label": label, "model": model_id, "mtp_n": mtp_n, "error": str(e)[:150], "queries": []}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait()


def write_report(results: list[dict], md_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# Overnight Multi-LLM Benchmark ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n",
        "| Model Variant | Avg In Tok | Avg TTFT (s) | Avg Total (s) | Est 100-tok (s) | Avg Out Tok | Prefill (t/s) | Gen (t/s) | Draft Acc | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        if r.get("error") and not r.get("avg_total_s"):
            lines.append(f"| {r['label']} | - | - | - | - | - | - | - | - | {r['error']} |")
        else:
            acc = f"{r['draft_acc']}/{r['draft_n']} ({100*r['draft_acc']/r['draft_n']:.1f}%)" if r.get("draft_n") else "-"
            lines.append(
                f"| {r['label']} | {r.get('avg_prompt_n','-')} | {r['avg_ttft_s']} | {r['avg_total_s']} | {r.get('norm_100_s','-')} | "
                f"{r.get('avg_pred_n','-')} | {r['avg_pp_ts']} | {r['avg_tg_ts']} | {acc} | {r.get('error') or 'ok'} |"
            )
    lines.append("\n## Sample Answers\n")
    for r in results:
        if r.get("error"):
            continue
        lines.append(f"### {r['label']}\n")
        for q in r["queries"]:
            lines.append(f"- **{q['qid']}** (TTFT {q['ttft_s']}s, Total {q['total_s']}s): {q['answer'][:260].replace(chr(10), ' ')}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight multi-LLM RAG benchmark")
    parser.add_argument("--models", nargs="*", help="Optional subset of model filenames")
    parser.add_argument("--backends", nargs="*", choices=["cpu", "gpu"], default=["cpu", "gpu"], help="Backends to test (default: cpu gpu)")
    parser.add_argument("--mtp-ns", nargs="*", type=int, default=[2, 3, 4], help="MTP n values (default: 2 3 4)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--download-only", action="store_true", help="Only download missing models and exit")
    args = parser.parse_args()

    selected = BENCH_MODELS
    if args.models:
        wanted = set(args.models)
        selected = [m for m in BENCH_MODELS if m[0] in wanted]

    if args.download_only:
        for fname, url, _ in selected:
            ensure_downloaded(fname, url)
        print("All selected models downloaded.", flush=True)
        return

    if not args.download_only:
        lock_fp = open("/tmp/bench_llms.lock", "w")
        try:
            fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[error] Another bench_llms.py is already running! Kill it first (pkill -f bench_llms.py).", file=sys.stderr, flush=True)
            sys.exit(1)

    if server.check_llama_health("http://127.0.0.1:8000") or server.check_llama_health("http://127.0.0.1:8082"):
        print("[warn] Port 8000 or 8082 appears active! Run './urza.sh off' first for clean benchmarks.", flush=True)

    all_chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    try:
        print("[embed] Pre-embedding 8 Czech queries with EmbeddingGemma 2...", flush=True)
        chunks_by_qid = select_top4_chunks_vector(all_chunks, BENCH_QUERIES)
        print("[embed] Done, embedder stopped. Starting LLM benchmarks...", flush=True)
    except Exception as e:
        print(f"[embed] Vector pre-embed failed ({e}), falling back to keyword match.", flush=True)
        chunks_by_qid = {qid: select_top4_chunks(all_chunks, lang, kws) for qid, _, lang, kws in BENCH_QUERIES}

    prepared_queries = [
        (qid, server.build_rag_messages(qtext, chunks_by_qid[qid], max_chunks=4, lang=lang))
        for qid, qtext, lang, _ in BENCH_QUERIES
    ]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    md_path = log_dir / f"bench_llms_{ts}.md"
    json_path = log_dir / f"bench_llms_{ts}.json"

    results: list[dict] = []
    for model_id, url, mtp_draft in selected:
        try:
            ensure_downloaded(model_id, url)
        except Exception as e:
            print(f"[skip] Download failed for {model_id}: {e}", flush=True)
            results.append({"label": model_id, "model": model_id, "mtp_n": None, "error": f"download failed: {e}", "queries": []})
            write_report(results, md_path, json_path)
            continue

        mtp_ok = bool(mtp_draft and (server.MODELS_DIR / mtp_draft).exists())
        variants: list[tuple[str, str | None, int | None]] = [(model_id, None, None)]
        if mtp_ok:
            for n in args.mtp_ns:
                variants.append((model_id, mtp_draft, n))

        for backend in args.backends:
            for mid, draft, n in variants:
                print(f"[run] {mid} ({backend}, mtp_n={n})...", flush=True)
                res = bench_model_variant(mid, backend, draft, n, prepared_queries, args.port, args.max_tokens)
                results.append(res)
                write_report(results, md_path, json_path)

    print(f"\n[done] Saved Markdown report: {md_path}", flush=True)
    print(f"[done] Saved JSON report:     {json_path}", flush=True)


if __name__ == "__main__":
    main()
