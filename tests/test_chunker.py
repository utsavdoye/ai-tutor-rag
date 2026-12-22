from app.chunker import chunk_pages


def page(number, *lines):
    return {"page": number, "text": "\n".join(lines)}


def facts(start, stop):
    """Ten-word sentences, each one different."""
    return [f"Fact {i} says sound needs a medium to travel." for i in range(start, stop)]


def test_chunks_are_about_target_size_and_overlap():
    chunks = chunk_pages([page(1, *facts(0, 60))], target_words=100, overlap_words=20)
    assert len(chunks) > 3
    for chunk in chunks[:-1]:
        assert 100 <= len(chunk["text"].split()) < 120
    for before, after in zip(chunks, chunks[1:]):
        first_sentence = after["text"].split(". ")[0]
        assert first_sentence in before["text"]  # the overlap
        assert after["text"] not in before["text"]  # but never a chunk that is only overlap


def test_section_and_pages_are_recorded():
    chunks = chunk_pages(
        [
            page(1, *facts(0, 3), "11.1 Production of Sound", *facts(3, 6)),
            page(2, *facts(6, 9), "11.2.1 SOUND WAVES ARE", "LONGITUDINAL", *facts(9, 12)),
        ]
    )
    assert [(c["section"], c["pages"]) for c in chunks] == [
        ("Introduction", [1]),
        ("11.1 Production of Sound", [1, 2]),  # the section continues on the next page
        ("11.2.1 SOUND WAVES ARE LONGITUDINAL", [2]),  # wrapped heading joined back together
    ]
    assert "Fact 2" in chunks[0]["text"] and "Fact 3" not in chunks[0]["text"]


def test_a_number_at_the_start_of_a_line_is_not_a_heading():
    chunks = chunk_pages([page(1, "How long will it take to travel", "1.5 km? It takes two seconds.")])
    assert [c["section"] for c in chunks] == ["Introduction"]


def test_text_without_full_stops_is_still_cut_into_chunks():
    chunks = chunk_pages([page(1, "word " * 1000)], target_words=100)
    assert len(chunks) >= 10
    assert max(len(c["text"].split()) for c in chunks) <= 200
