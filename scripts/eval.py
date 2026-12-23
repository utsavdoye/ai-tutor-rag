"""Ask every golden question for real and score the answer, the refusal and the picture.

Run:  .venv/bin/python -m scripts.eval sample/Sound.pdf      (needs Ollama, not the server)
Compare settings by putting them in front, e.g.  MIN_SIM=0.45 IMG_MIN_SIM=0.50 .venv/bin/python -m ...
"""

import json
import sys
from pathlib import Path

from app import config, images, rag
from app.chunker import chunk_pages
from app.extract import extract_pages

golden = json.loads(Path("tests/golden.json").read_text())
chunks = chunk_pages(extract_pages(Path(sys.argv[1]).read_bytes()))
vectors = rag.embed_chunks(chunks)
items = images.load_images()
image_vectors = images.embed_images(items)

answers, refusals, pictures = [], [], []
for case in golden:
    result = rag.answer(case["q"], chunks, vectors)
    image = images.pick_image(result["question"], result, items, image_vectors)
    image_id = image["id"] if image else None

    if case.get("expect_refusal"):
        ok = not result["grounded"]
        refusals.append(ok)
    else:  # right = not a refusal, has at least one expected word, and none of the wrong ones
        text = result["answer"].lower()
        ok = result["grounded"] and any(w in text for w in case["expect_words"])
        ok = ok and not any(w in text for w in case.get("wrong_words", []))
        answers.append(ok)
    if "expect_image" in case:  # left out where a picture and no picture are both fine
        pictures.append(image_id == case["expect_image"])
        ok = ok and pictures[-1]
    print(f"{'ok   ' if ok else 'CHECK'} {result['top_score']:.2f} {str(image_id):8} {case['q']}")
    if not ok:
        print(f"      {result['answer'][:200]!r}")

print(f"\nMIN_SIM={config.MIN_SIM} IMG_MIN_SIM={config.IMG_MIN_SIM}")
for name, marks in (("answers", answers), ("refusals", refusals), ("pictures", pictures)):
    print(f"  {name:8} {sum(marks)}/{len(marks)}")
