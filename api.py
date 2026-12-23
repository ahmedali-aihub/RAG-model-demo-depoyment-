"""FastAPI version of the RAG chatbot.

Run:   python -m uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs to try the endpoints.
"""

import logging
import shutil
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

import rag   # all the RAG logic lives in rag.py

ALLOWED_TYPES = (".pdf", ".txt")

# Only one upload may change the database at a time
index_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: set up the database and the LLM."""
    sys.stdout.reconfigure(errors="replace")
    logging.getLogger("google_genai.models").setLevel(logging.ERROR)

    api_key = rag.get_api_key()
    app.state.store = rag.open_vector_store(api_key)
    app.state.llm = rag.create_llm(api_key)
    try:
        rag.index_documents(app.state.store)   # index files already in data/
    except Exception as error:
        print(f"Indexing failed: {error}. Restart or upload a file to try again.")
    yield


app = FastAPI(title="Document RAG API", lifespan=lifespan)


# ---------- Request and response shapes ----------
class Question(BaseModel):
    question: str


class Source(BaseModel):
    file: str
    pages: list[int]


class Answer(BaseModel):
    answer: str
    sources: list[Source]


# ---------- Endpoints ----------
@app.get("/")
def home():
    """Check that the API is running and see which documents are loaded."""
    stored = app.state.store.get(include=["metadatas"])["metadatas"]
    return {
        "message": "RAG API is running. Open /docs to try it.",
        "documents": sorted({info["source"] for info in stored}),
    }


@app.post("/predict", response_model=Answer)
def predict(body: Question):
    """Ask the chatbot a question about the loaded documents."""
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "The question is empty.")
    if not app.state.store.get(include=[])["ids"]:
        raise HTTPException(400, "No documents yet. Upload one with /upload first.")

    try:
        answer, sources = rag.answer_question(app.state.store, app.state.llm, question)
    except Exception as error:
        raise HTTPException(503, f"Gemini request failed: {error}")

    citations = [] if rag.is_no_answer(answer) else rag.get_citations(sources)
    return {"answer": answer, "sources": citations}


@app.post("/upload")
def upload(file: UploadFile):
    """Add a PDF or TXT file to the chatbot's documents."""
    # Keep only the file name, so nobody can write outside the data folder
    name = Path((file.filename or "").replace("\\", "/")).name
    if Path(name).suffix.lower() not in ALLOWED_TYPES:
        raise HTTPException(400, "Only PDF and TXT files are allowed.")

    with tempfile.TemporaryDirectory() as temp_dir:
        # Save to a temporary place first, and check the file is readable
        temp_path = Path(temp_dir) / name
        with temp_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        try:
            has_text = any(text for _, text in rag.read_pages(temp_path))
        except Exception:
            raise HTTPException(400, "Could not read this file. Is it damaged?")
        if not has_text:
            raise HTTPException(400, "No text found in this file (scanned PDF?).")

        with index_lock:
            shutil.move(temp_path, rag.DATA_DIR / name)
            try:
                total = rag.index_documents(app.state.store)
            except Exception as error:
                raise HTTPException(503, f"Indexing failed: {error}. Upload again to resume.")

    return {"message": f"{name} uploaded and indexed.", "total_chunks": total}
