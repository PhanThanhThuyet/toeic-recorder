
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from datetime import datetime
import uuid
import os

app = FastAPI(title="TOEIC Recorder API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("/tmp/toeic_audio")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_SIZE = 25 * 1024 * 1024  # 25 MB


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "TOEIC Recorder API is running"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "Missing filename")

    data = await file.read(MAX_SIZE + 1)

    if len(data) == 0:
        raise HTTPException(400, "Audio file is empty")

    if len(data) > MAX_SIZE:
        raise HTTPException(413, "Audio file is too large")

    extension = Path(file.filename).suffix or ".webm"
    filename = f"{uuid.uuid4().hex}{extension}"
    filepath = UPLOAD_DIR / filename

    with open(filepath, "wb") as f:
        f.write(data)

    return {
        "success": True,
        "filename": filename,
        "size_bytes": len(data),
        "uploaded_at": datetime.utcnow().isoformat()
    }
