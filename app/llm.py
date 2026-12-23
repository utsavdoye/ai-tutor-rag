"""The only file that talks to Ollama: embed() turns text into vectors, chat() asks the model.

If Ollama is down or slow, httpx raises httpx.HTTPError. We let it travel up so the API
layer can turn it into one clear "model not available" response.
"""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

# nomic-embed-text is trained with a task prefix on every text: one for the passages we
# store, one for the questions we search with. Callers must say which one they mean.
DOCUMENT = "search_document: "
QUERY = "search_query: "

BATCH = 16  # texts per request: one request per text is slow, one giant request can time out


def _fake_embed(text: str) -> np.ndarray:
    """Offline stand-in: count words into 256 hashed buckets. Good enough to test plumbing."""
    v = np.zeros(256, dtype="float32")
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
    return v


def embed(texts: list[str], prefix: str) -> np.ndarray:
    """Return one unit-length vector per text, as a float32 matrix of shape (n, d)."""
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        rows = []
        for i in range(0, len(texts), BATCH):
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": [prefix + t for t in texts[i : i + BATCH]]},
                timeout=120,
            )
            r.raise_for_status()
            rows += r.json()["embeddings"]
        m = np.array(rows, dtype="float32")
    # Unit length means a plain dot product of two vectors is their cosine similarity.
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1  # an all-zero vector stays zero instead of dividing by zero
    return m / norms


def chat(system: str, user: str) -> str:
    """One question in, one answer out. No memory: every call stands alone."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    r = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            # Low temperature keeps the model close to the context instead of being creative.
            # num_ctx is the prompt budget in tokens: the rules, up to 10 chunks and the question fit.
            # num_predict stops an answer that would never end. The longest real one we saw used 354.
            "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 500},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
