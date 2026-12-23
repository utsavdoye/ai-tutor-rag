import httpx
import pytest
from fastapi.testclient import TestClient
from test_extract import make_pdf

from app import config, llm
from app.main import app

client = TestClient(app)
CHAPTER = make_pdf((60, 80, 520, 400, "A school bell makes sound when it vibrates. " * 8))


@pytest.fixture(autouse=True)
def data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))  # keep test uploads out of data/
    return tmp_path


def upload(content, name="chapter.pdf"):
    return client.post("/upload", files={"file": (name, content)})


def ollama_is_down(*args):
    raise httpx.ConnectError("connection refused")


def test_home_page_opens():
    response = client.get("/")
    assert response.status_code == 200 and "<title>AI Tutor</title>" in response.text


def test_upload_stores_the_chapter_under_a_new_id_each_time(data_dir):
    first, second = upload(CHAPTER), upload(CHAPTER)
    assert first.status_code == 200
    assert first.json()["pages"] == 1 and first.json()["chunks"] >= 1
    assert first.json()["topicId"] != second.json()["topicId"]
    assert len(list(data_dir.iterdir())) == 2


@pytest.mark.parametrize(
    "content, status, message",
    [
        (b"just text, renamed to .pdf", 400, "not a real PDF"),
        (b"%PDF-1.7 but broken after that", 422, "Not a valid PDF"),
        (make_pdf(), 422, "No readable text"),  # a blank page, like a scan without OCR
    ],
)
def test_bad_files_get_a_clear_error_and_store_nothing(data_dir, content, status, message):
    response = upload(content)
    assert response.status_code == status and message in response.json()["detail"]
    assert list(data_dir.iterdir()) == []


def test_too_large_a_file_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "MAX_PDF_MB", 0)
    assert upload(CHAPTER).status_code == 413


def test_upload_while_ollama_is_down(monkeypatch, data_dir):
    monkeypatch.setattr(llm, "embed", ollama_is_down)
    response = upload(CHAPTER)
    assert response.status_code == 503 and "Ollama" in response.json()["detail"]
    assert list(data_dir.iterdir()) == []


@pytest.fixture
def topic(monkeypatch):
    monkeypatch.setattr(config, "MIN_SIM", 0.2)  # word-count vectors score lower than real ones
    monkeypatch.setattr(config, "IMG_MIN_SIM", 0.3)
    return upload(CHAPTER).json()["topicId"]


def ask(topic_id, question):
    return client.post("/chat", json={"topicId": topic_id, "question": question})


def test_chat_returns_answer_sources_and_a_picture_that_loads(topic):
    body = ask(topic, "How does a school bell make sound?").json()
    assert body["answer"] and body["debug"]["grounded"]
    assert body["sources"][0]["pages"] == [1]
    assert body["image"]["id"] == "img_001"
    assert client.get(body["image"]["url"]).headers["content-type"] == "image/png"


def test_chat_refuses_without_sources_or_picture(topic):
    body = ask(topic, "Who won the cricket world cup?").json()
    assert "couldn't find" in body["answer"]
    assert body["image"] is None and body["sources"] == []


@pytest.mark.parametrize("question", ["", "     ", "x" * 5000])
def test_empty_or_huge_question(topic, question):
    assert ask(topic, question).status_code == 422


@pytest.mark.parametrize("topic_id, status", [("not-an-id", 400), ("0123456789ab", 404)])
def test_bad_or_unknown_topic(topic_id, status):
    assert ask(topic_id, "What is sound?").status_code == status
    assert client.get(f"/images/{topic_id}").status_code == status


def test_images_lists_every_diagram_with_its_url(topic):
    listed = client.get(f"/images/{topic}").json()
    assert len(listed) == 6 and all(item["url"].startswith("/static/images/") for item in listed)


def test_chat_while_ollama_is_down(topic, monkeypatch):
    monkeypatch.setattr(llm, "embed", ollama_is_down)
    response = ask(topic, "What is sound?")
    assert response.status_code == 503 and "Ollama" in response.json()["detail"]
