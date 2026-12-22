"""The front desk: check what comes in, call the other modules, return JSON or a clear error."""

import logging
import secrets
import threading

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from . import config as C
from . import rag, store
from .chunker import chunk_pages
from .extract import extract_pages

app = FastAPI(title="AI Tutor")
log = logging.getLogger("uvicorn.error")
PDF_LOCK = threading.Lock()  # PyMuPDF must not be used from two threads at the same time


@app.exception_handler(httpx.HTTPError)
def model_not_available(request: Request, error: httpx.HTTPError):
    """Any failed call to Ollama, from any endpoint, ends up here."""
    log.error("Ollama call failed: %r", error)
    message = "The AI model is not available right now. Check that Ollama is running, then try again."
    return JSONResponse({"detail": message}, status_code=503)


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
