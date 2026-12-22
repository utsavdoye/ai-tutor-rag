"""Clean page text -> overlapping chunks of about 140 words, each tagged with pages and section."""

import re

# A sentence ends at . ! or ? followed by a capital, a digit or a bracket.
# "Fig. 11.4" looks like that too, so it is excluded.
SENTENCE_END = re.compile(r"(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z0-9(])")
# "11.2 Propagation of Sound" or "11.3.1 ECHO". The capital letter keeps out "1.5 km?".
HEADING = re.compile(r"\d{1,2}\.\d{1,2}(\.\d{1,2})? [A-Z].{2,80}")


def _words(text: str) -> int:
    return len(text.split())


def _sentences(pages):
    """Yield (sentence, page number, section title) in reading order."""
    section = "Introduction"
    for page in pages:
        # Group this page's lines under the heading they follow: [section title, lines].
        groups = [[section, []]]
        for line in page["text"].split("\n"):
            if HEADING.fullmatch(line):
                groups.append([line, []])
            elif len(groups) > 1 and not groups[-1][1] and line.isupper():
                groups[-1][0] += " " + line  # a long heading wrapped onto a second line
            else:
                groups[-1][1].append(line)
        # Joining the lines first undoes the PDF's hard line wraps.
        for section, lines in groups:  # the last section carries over to the next page
            for sentence in SENTENCE_END.split(" ".join(lines)):
                if sentence:
                    yield sentence, page["page"], section


def _tail(buffer, overlap_words, limit):
    """The last sentences of a chunk, about overlap_words long, repeated to start the next one."""
    tail, count = [], 0
    for sentence, page in reversed(buffer):
        if count >= overlap_words or count + _words(sentence) > limit:
            break
        tail.insert(0, (sentence, page))
        count += _words(sentence)
    return tail


def chunk_pages(pages, target_words=140, overlap_words=30):
    """Pack sentences into chunks of about target_words. A chunk never mixes two sections."""
    chunks = []
    buffer = []  # (sentence, page) pairs waiting to become a chunk
    fresh = 0  # how many of them are new, i.e. not overlap copied from the previous chunk
    section = None

    def close(keep_overlap):
        nonlocal buffer, fresh
        if fresh:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": " ".join(sentence for sentence, _ in buffer),
                    "pages": sorted({page for _, page in buffer}),
                    "section": section,
                }
            )
        # The overlap may be at most half a chunk, or chunks would mostly repeat each other.
        buffer = _tail(buffer, overlap_words, target_words // 2) if keep_overlap else []
        fresh = 0

    for sentence, page, sentence_section in _sentences(pages):
        if sentence_section != section:
            close(keep_overlap=False)
            section = sentence_section
        # A "sentence" with no full stop (a table, a formula) could be huge: cut it by words.
        words = sentence.split()
        for start in range(0, len(words), target_words):
            buffer.append((" ".join(words[start : start + target_words]), page))
            fresh += 1
            if sum(_words(s) for s, _ in buffer) >= target_words:
                close(keep_overlap=True)
    close(keep_overlap=False)
    return chunks
