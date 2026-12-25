#!/usr/bin/env python3
"""Long-context KV Q4 vs Q8 regression & benchmark suite for Muse-Glimmer-1.5-30B-FQ4.

Measures:
1. Deep Needle-in-a-Haystack (NIAH) exact retrieval beyond the 2048 SWA window (default 16K & 32K)
   under identical greedy prompts for ENGINE_KV_Q4=1 vs ENGINE_KV_Q8=1, plus prefill/decode/VRAM stats.
2. Long-context perplexity (--ppl-ctx 8192, scoring positions [4096..8191] strictly past SWA-2048)
   on a deterministic real source+docs token stream.
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.output import MuseParser  # noqa: E402


def build_corpus_text() -> str:
    """Collect deterministic repo markdown + C++ + Python source text for haystack & PPL."""
    files = [
        REPO / "README.md",
        REPO / "ARCHITECTURE.md",
        REPO / "PERFORMANCE.md",
        REPO / "SERVING.md",
        REPO / "INT4.md",
        REPO / "docs/muse-glimmer.md",
        REPO / "src/muse.cpp",
        REPO / "src/dflash2.cpp",
        REPO / "src/vision.cpp",
        REPO / "src/model.cpp",
        REPO / "src/serve.cpp",
        REPO / "shifter_serve/generation.py",
        REPO / "shifter_serve/engine.py",
    ]
    parts = []
    for p in files:
        if p.is_file():
            parts.append(f"\n### FILE: {p.relative_to(REPO)}\n" + p.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def make_niah_prompt(tok, corpus_ids, target_len: int, depth: float, code: str, city: str) -> str:
    needle = (
        f"\n[CONFIDENTIAL AUDIT RECORD] The vault verification code for project AURORA-780M "
        f"is {code}, stored in the {city} facility.\n"
    )
    needle_ids = tok.encode(needle, add_special_tokens=False).ids
    overhead = 260
    hay_total = max(512, target_len - len(needle_ids) - overhead)
    pre_n = int(hay_total * depth)
    post_n = hay_total - pre_n
    # Tile corpus_ids cleanly to reach arbitrary lengths (up to 100K+).
    rep = (hay_total // len(corpus_ids)) + 2
    tiled = (corpus_ids * rep)
    pre_txt = tok.decode(tiled[:pre_n], skip_special_tokens=True)
    post_txt = tok.decode(tiled[pre_n:pre_n + post_n], skip_special_tokens=True)
    return (
        "Read the following technical archive carefully. A single CONFIDENTIAL AUDIT RECORD is embedded inside.\n\n"
        f"{pre_txt}{needle}{post_txt}\n\n"
        "Question: What is the vault verification code and facility city for project AURORA-780M? "
        "Reply concisely with both values."
    )


def run_niah_mode(mode: str, model_path: str, draft_path: str, lengths: list[int], depth: float):
    env_prev = {k: os.environ.get(k) for k in ("ENGINE_KV_Q4", "ENGINE_KV_Q8")}
    os.environ["ENGINE_KV_Q4"] = "1" if mode == "q4" else "0"
    os.environ["ENGINE_KV_Q8"] = "1" if mode == "q8" else "0"
    try:
        cap = max(lengths) + 2048
        args = SimpleNamespace(
            model=model_path,
            draft=draft_path,
            engram="", mmproj="none", image_max_tokens=4096,
            engine=str(REPO / "build/engine"), name=None, host="127.0.0.1", port=8000,
            capacity=cap, cache_dir="",
            reasoning_budget=-1, session_slots=0, session_max_tokens=32768, kv_budget=0,
            worker_stall_timeout=600.0, max_tokens=0,
            temperature=0.0, top_p=1.0, top_k=0,
            no_thinking=False, no_preserve_thinking=False, tool_grammar=False,
            preempt=False, preempt_chunk=512, spec_k=15, mtp_vocab=0, mtp_file="",
        )
        m = Model(args)
        corpus_ids = m.tok.encode(build_corpus_text(), add_special_tokens=False).ids
        results = []
        for idx, length in enumerate(lengths):
            code = f"K9-{471829 + idx * 1317}"
            city = ["Zurich", "Reykjavik", "Kyoto", "Oslo"][idx % 4]
            user_text = make_niah_prompt(m.tok, corpus_ids, length, depth, code, city)
            body = {
                "messages": [{"role": "user", "content": user_text}],
                "reasoning_effort": "low",
                "max_tokens": 128,
                "temperature": 0.0,
            }
            prompt = m.template.render(messages=body["messages"], tools=None, add_generation_prompt=True,
                                       **m.template_kwargs(body))
            ids = m.tok.encode(prompt, add_special_tokens=False).ids
            ip = MuseParser(initial_mode="header")
            stats = {}
            for delta, _ in m.run(ids, body, stats_out=stats):
                if delta:
                    ip.feed(delta)
            ip.finalize()
            mem = m.engine.call(op="mem_info")
            ans = (ip.content or ip.reasoning).strip()
            ok = (code in ans) and (city.lower() in ans.lower())
            prefill_tps = stats["prefilled"] / max(stats["prefill_s"], 1e-6)
            ms_rnd = (stats["decode_s"] * 1000.0 / stats["spec_rounds"]) if stats.get("spec_rounds") else 0.0
            rec = {
                "mode": mode,
                "target_len": length,
                "prompt_tokens": stats["prompt_tokens"],
                "needle_dist_tok": int(stats["prompt_tokens"] * (1.0 - depth)),
                "ok": ok,
                "prefill_tps": prefill_tps,
                "decode_tps": stats["tok_s"],
                "spec_per_rnd": (stats["completion_tokens"] / stats["spec_rounds"]) if stats.get("spec_rounds") else 0.0,
                "ms_per_rnd": ms_rnd,
                "gpu_gib": mem["allocated_bytes"] / (1024 ** 3),
                "answer": ans[:120],
            }
            results.append(rec)
            print(f"[NIAH {mode.upper()} @{rec['prompt_tokens']}tok, dist~{rec['needle_dist_tok']}] "
                  f"pass={ok} prefill={prefill_tps:.1f} tok/s decode={rec['decode_tps']:.1f} tok/s "
                  f"({ms_rnd:.1f} ms/rnd, {rec['spec_per_rnd']:.2f}/rnd) vram={rec['gpu_gib']:.2f} GiB | {rec['answer']!r}",
                  flush=True)
        m.engine.p.terminate()
        m.engine.p.wait(timeout=5)
        return results
    finally:
        for k, v in env_prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_ppl_mode(mode: str, model_path: str, tok_bin: Path, ppl_ctx: int, ppl_chunks: int):
    env = dict(os.environ)
    env["ENGINE_KV_Q4"] = "1" if mode == "q4" else "0"
    env["ENGINE_KV_Q8"] = "1" if mode == "q8" else "0"
    cmd = [
        str(REPO / "build/engine"),
        "--model", model_path,
        "--spv", str(REPO / "build/spv"),
        "--ppl", str(tok_bin),
        "--ppl-ctx", str(ppl_ctx),
        "--ppl-chunks", str(ppl_chunks),
        "--capacity", str(ppl_ctx),
    ]
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    dt = time.monotonic() - t0
    m = re.search(r"PPL\s+([0-9.]+)\s+over\s+(\d+)\s+tokens", p.stdout)
    ppl = float(m.group(1)) if m else float("nan")
    ntok = int(m.group(2)) if m else 0
    print(f"[PPL {mode.upper()} ctx={ppl_ctx} scored={ntok} (pos {ppl_ctx//2}..{ppl_ctx-1})] "
          f"PPL={ppl:.4f} ({dt:.1f}s)", flush=True)
    return {"mode": mode, "ppl": ppl, "scored": ntok, "ctx": ppl_ctx, "seconds": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf")
    ap.add_argument("--draft", default="models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-FQ4.gguf")
    ap.add_argument("--modes", default="q4,q8", help="Comma-separated KV modes: q4,q8,fp16")
    ap.add_argument("--lengths", default="16384,32768", help="Comma-separated NIAH prompt lengths")
    ap.add_argument("--depth", type=float, default=0.15, help="Needle fractional depth (0.15 = 85%% back)")
    ap.add_argument("--ppl-ctx", type=int, default=8192, help="Long-context PPL window (0 to skip)")
    ap.add_argument("--ppl-chunks", type=int, default=1)
    args = ap.parse_args()

    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    all_niah = []
    for mode in modes:
        all_niah.extend(run_niah_mode(mode, args.model, args.draft, lengths, args.depth))

    all_ppl = []
    if args.ppl_ctx > 0:
        from tokenizers import Tokenizer
        tok_path = Path(args.model).resolve().parent / "tokenizer.json"
        tok = Tokenizer.from_file(str(tok_path))
        ids = tok.encode(build_corpus_text(), add_special_tokens=False).ids
        need = args.ppl_ctx * args.ppl_chunks + 16
        ids = (ids * ((need // len(ids)) + 2))[:need]
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(struct.pack(f"<{len(ids)}I", *ids))
            tok_bin = Path(f.name)
        try:
            for mode in modes:
                all_ppl.append(run_ppl_mode(mode, args.model, tok_bin, args.ppl_ctx, args.ppl_chunks))
        finally:
            tok_bin.unlink(missing_ok=True)

    print("\n=== SUMMARY ===")
    for r in all_niah:
        print(f"NIAH {r['mode'].upper():4s} {r['prompt_tokens']:6d} tok | pass={str(r['ok']):5s} | "
              f"prefill {r['prefill_tps']:5.1f} tok/s | decode {r['decode_tps']:5.1f} tok/s "
              f"({r['ms_per_rnd']:5.1f} ms/rnd, {r['spec_per_rnd']:.2f}/rnd) | VRAM {r['gpu_gib']:.2f} GiB")
    for r in all_ppl:
        print(f"PPL  {r['mode'].upper():4s} ctx={r['ctx']} (pos {r['ctx']//2}..{r['ctx']-1}) | PPL={r['ppl']:.4f}")


if __name__ == "__main__":
    main()
