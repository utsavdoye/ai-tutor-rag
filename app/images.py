"""Question + answer -> the one diagram that fits, or None. A wrong picture is worse than no picture."""

import json
from pathlib import Path

import numpy as np

from . import config as C
from . import llm


def load_images() -> list[dict]:
    """The hand-written description of every diagram, plus the URL the browser loads it from."""
    items = json.loads(Path("data/images.json").read_text())
    return [{**item, "url": f"/static/images/{item['filename']}"} for item in items]


def embed_images(items: list[dict]) -> np.ndarray:
    """One vector per diagram, made from its words. The model never sees the picture itself."""
    texts = [f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items]
    return llm.embed(texts, llm.DOCUMENT)


def pick_image(question: str, result: dict, items: list[dict], vectors: np.ndarray) -> dict | None:
    """The best diagram for this question and rag.answer() result, or None if none is close enough."""
    if not result["grounded"]:
        return None  # never decorate a refusal

    # The question counts more, because the answer can wander into side topics.
    by_question, by_answer = llm.embed([question, result["answer"][:500]], llm.QUERY) @ vectors.T
    scores = 0.6 * by_question + 0.4 * by_answer

    # A small bonus for each keyword that is really used, e.g. "bell" or "rubber band".
    text = f"{question} {result['answer']}".lower()
    scores += [0.03 * sum(word in text for word in item["keywords"]) for item in items]

    best = int(np.argmax(scores))
    if scores[best] < C.IMG_MIN_SIM:
        return None
    return {**items[best], "score": round(float(scores[best]), 3)}
