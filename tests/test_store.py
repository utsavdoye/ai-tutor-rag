import numpy as np
import pytest

from app import config, store


def test_save_then_load_gives_the_same_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    chunks = [{"id": "c000", "text": "A bell vibrates.", "pages": [1], "section": "Introduction"}]
    vectors = np.eye(1, 4, dtype="float32")
    assert store.load("abc123abc123") is None  # nothing uploaded yet
    store.save("abc123abc123", chunks, vectors)
    loaded_chunks, loaded_vectors = store.load("abc123abc123")
    assert loaded_chunks == chunks
    assert np.array_equal(loaded_vectors, vectors)


@pytest.mark.parametrize("topic_id", ["../../etc", "", "ABC123ABC123", "abc123abc123/.."])
def test_ids_that_could_escape_the_data_folder_are_rejected(topic_id):
    with pytest.raises(ValueError):
        store.load(topic_id)
