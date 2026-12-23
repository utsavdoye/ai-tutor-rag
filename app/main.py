"""The front desk: check what comes in, call the other modules, return JSON or a clear error."""

import logging
import secrets
import threading
from functools import lru_cache
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import config as C
from . import images, rag, store
from .chunker import chunk_pages
from .extract import extract_pages

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
log = logging.getLogger("uvicorn.error")
PDF_LOCK = threading.Lock()  # PyMuPDF must not be used from two threads at the same time
IMAGES = images.load_images()


@lru_cache
def image_vectors():
    """Built on the first question and then remembered, so the server can start without Ollama."""
    return images.embed_images(IMAGES)


@app.exception_handler(httpx.HTTPError)
def model_not_available(request: Request, error: httpx.HTTPError):
    """Any failed call to Ollama, from any endpoint, ends up here."""
    log.error("Ollama call failed: %r", error)
    message = "The AI model is not available right now. Check that Ollama is running, then try again."
    return JSONResponse({"detail": message}, status_code=503)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("static/index.html")


# The endpoints are plain "def", not "async def", because they take seconds. FastAPI runs plain
# functions in separate threads, so one slow request does not freeze the server for everyone else.
@app.post("/upload")
def upload(file: UploadFile):
    if file.size > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    pdf = file.file.read()
    if not pdf.startswith(b"%PDF"):  # look inside: a renamed .txt still ends in .pdf
        raise HTTPException(400, "File is not a real PDF")

    try:
        with PDF_LOCK:
            pages = extract_pages(pdf)
    except ValueError as error:
        raise HTTPException(422, str(error))
    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text in this PDF")

    # Nothing is stored until every step above and the embedding have worked.
    vectors = rag.embed_chunks(chunks)
    topic_id = secrets.token_hex(6)  # 12 random characters, new for every upload
    store.save(topic_id, chunks, vectors)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class ChatRequest(BaseModel):
    topicId: str
    # Spaces are removed first, so a question made only of spaces counts as empty.
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]


def load_topic(topic_id: str):
    """The saved chapter as (chunks, vectors), or the right error for the browser."""
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.post("/chat")
def chat(body: ChatRequest):
    chunks, vectors = load_topic(body.topicId)
    result = rag.answer(body.question, chunks, vectors)
    return {
        "answer": result["answer"],
        "image": images.pick_image(result["question"], result, IMAGES, image_vectors()),
        "sources": result["sources"],
        "debug": {"top_score": result["top_score"], "grounded": result["grounded"]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    load_topic(topic_id)  # only to answer 400 or 404: every chapter shares the same six diagrams
    return IMAGES
