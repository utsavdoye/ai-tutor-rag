import numpy as np

from app import llm


def test_embed_returns_unit_vectors():
    m = llm.embed(["sound needs a medium", "", "sound needs a medium"], llm.DOCUMENT)
    assert m.shape == (3, 256)
    assert np.isclose(np.linalg.norm(m[0]), 1)
    assert np.isclose(m[0] @ m[2], 1)  # same text => cosine similarity 1
    assert not np.isnan(m[1]).any()  # empty text must not divide by zero
