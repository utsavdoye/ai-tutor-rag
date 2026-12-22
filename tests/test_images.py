from pathlib import Path

import pytest

from app import config
from app.images import embed_images, load_images, pick_image

ITEMS = load_images()


@pytest.fixture(autouse=True)
def cutoff(monkeypatch):
    monkeypatch.setattr(config, "IMG_MIN_SIM", 0.3)  # word-count vectors score lower than real ones


def pick(question, answer, grounded=True):
    return pick_image(question, {"answer": answer, "grounded": grounded}, ITEMS, embed_images(ITEMS))


def test_every_picture_is_described_once_and_exists():
    described = sorted(item["filename"] for item in ITEMS)
    assert described == sorted(p.name for p in Path("static/images").glob("*.png"))
    assert len({item["id"] for item in ITEMS}) == len(ITEMS)


def test_picks_the_matching_picture():
    image = pick("How does a school bell make sound?", "The hammer makes the bell vibrate.")
    assert image["id"] == "img_001"
    assert image["url"] == "/static/images/SchoolBellVibration.png"


def test_no_picture_when_nothing_is_close():
    assert pick("What is the speed of light?", "Light travels faster than anything else.") is None


def test_no_picture_next_to_a_refusal():
    # The question matches the bell picture perfectly, but the tutor refused to answer.
    assert pick("How does a school bell make sound?", "I couldn't find that.", grounded=False) is None
