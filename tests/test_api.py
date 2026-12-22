import httpx
import pytest
from fastapi.testclient import TestClient
from test_extract import make_pdf

from app import config, llm
from app.main import app

client = TestClient(app)
CHAPTER = make_pdf((60, 80, 520, 400, "Sound is made when an object vibrates. " * 8))


@pytest.fixture(autouse=True)
def data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))  # keep test uploads out of data/
    return tmp_path


def upload(content, name="chapter.pdf"):
    return client.post("/upload", files={"file": (name, content)})


def ollama_is_down(*args):
    raise httpx.ConnectError("connection refused")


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
