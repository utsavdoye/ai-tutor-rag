import pytest

from app import config, llm, rag

CHUNKS = [
    {"id": "c000", "section": "11.1 Production of Sound", "pages": [1], "text": "A vibrating bell makes sound."},
    {"id": "c001", "section": "11.3.1 ECHO", "pages": [8, 9], "text": "Reflected waves return to the ear."},
]


@pytest.fixture
def chat(monkeypatch):
    """Replace the chat model: record every prompt, and answer with whatever chat.reply says."""

    def fake_chat(system, user):
        fake_chat.prompts.append(user)
        return fake_chat.reply

    fake_chat.prompts, fake_chat.reply = [], "An echo is reflected sound."
    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(config, "MIN_SIM", 0.2)  # the word-count vectors score lower than real ones
    return fake_chat


def ask(question):
    return rag.answer(question, CHUNKS, rag.embed_chunks(CHUNKS))


def test_answer_uses_the_best_chunk_and_cites_it(chat):
    # "echo" appears only in the section title, so this also proves titles are embedded.
    result = ask("What is an echo?")
    assert result["grounded"] and result["answer"] == chat.reply
    assert result["sources"][0]["id"] == "c001" and result["sources"][0]["pages"] == [8, 9]
    assert "[11.3.1 ECHO]" in chat.prompts[0] and "What is an echo?" in chat.prompts[0]


def test_unrelated_question_is_refused_without_calling_the_model(chat):
    result = ask("Who won the cricket world cup?")
    assert result["answer"] == rag.REFUSAL and not result["grounded"] and result["sources"] == []
    assert chat.prompts == []


def test_refusal_written_by_the_model_is_not_marked_grounded(chat):
    chat.reply = "I couldn’t find that in this chapter."  # curly apostrophe, as models often write
    result = ask("What is an echo?")
    assert result["answer"] == rag.REFUSAL and not result["grounded"] and result["sources"] == []
