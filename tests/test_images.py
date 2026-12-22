import json
from pathlib import Path

ITEMS = json.loads(Path("data/images.json").read_text())


def test_every_picture_is_described_once_and_exists():
    described = sorted(item["filename"] for item in ITEMS)
    assert described == sorted(p.name for p in Path("static/images").glob("*.png"))
    assert len({item["id"] for item in ITEMS}) == len(ITEMS)
