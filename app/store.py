"""Keep one uploaded chapter on disk: data/<topicId>/chunks.json and vectors.npy."""

import json
import re
from pathlib import Path

import numpy as np

from . import config as C


def _folder(topic_id: str) -> Path:
    # The id arrives from the browser, so it is not trusted. Accepting only the shape we
    # hand out (12 hex characters) means "../../etc" can never point outside data/.
    if not re.fullmatch(r"[0-9a-f]{12}", topic_id):
        raise ValueError("bad topicId")
    return Path(C.DATA_DIR) / topic_id


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    folder = _folder(topic_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chunks.json").write_text(json.dumps(chunks))
    np.save(folder / "vectors.npy", vectors)


def load(topic_id: str):
    """Return (chunks, vectors), or None if nothing was uploaded under this id."""
    folder = _folder(topic_id)
    if not (folder / "vectors.npy").exists():
        return None
    return json.loads((folder / "chunks.json").read_text()), np.load(folder / "vectors.npy")
