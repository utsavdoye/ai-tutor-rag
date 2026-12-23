"""Measure retrieval: which chunk size finds the right text, and where to put the refusal cut-off.

Run:  .venv/bin/python -m scripts.calibrate sample/Sound.pdf
Only the embedding model is used, so this takes seconds.
"""

import json
import sys
from pathlib import Path

from app import config, llm, rag
from app.chunker import chunk_pages
from app.extract import extract_pages

golden = json.loads(Path("tests/golden.json").read_text())
real = [case for case in golden if "source" in case]
refuse = [case for case in golden if case.get("expect_refusal")]
pages = extract_pages(Path(sys.argv[1]).read_bytes())


def scores(cases, vectors):
    """One row per question, one column per chunk."""
    return llm.embed([case["q"] for case in cases], llm.QUERY) @ vectors.T


print(f"Chunk size: is the sentence that answers the question in the chunks we find? ({len(real)} questions)")
for target in (80, 140, 250):
    chunks = chunk_pages(pages, target_words=target)
    ranks = []
    for case, row in zip(real, scores(real, rag.embed_chunks(chunks))):
        best_first = [chunks[i]["text"] for i in (-row).argsort()]
        ranks.append(next(n for n, text in enumerate(best_first, start=1) if case["source"] in text))
    first, top_k = sum(r == 1 for r in ranks), sum(r <= config.TOP_K for r in ranks)
    print(f"  {target:3} words: {len(chunks)} chunks, best chunk {first}, top {config.TOP_K} {top_k}")

vectors = rag.embed_chunks(chunk_pages(pages))
real_top, refuse_top = scores(real, vectors).max(axis=1), scores(refuse, vectors).max(axis=1)
print("\nRefusal cut-off (MIN_SIM), before the chat model is asked")
print(f"  lowest real question {real_top.min():.3f}, highest question to refuse {refuse_top.max():.3f}")
for cutoff in (0.45, 0.50, 0.55, 0.58, 0.60, 0.62, 0.65):
    blocked, stopped = (real_top < cutoff).sum(), (refuse_top < cutoff).sum()
    print(f"  {cutoff:.2f}: real questions blocked {blocked}/{len(real)}, others stopped {stopped}/{len(refuse)}")
