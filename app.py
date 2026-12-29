
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from google import genai
from pathlib import Path
from datetime import datetime, timezone

import tempfile
import os
import logging

# =========================
# CONFIGURATION
# =========================

app = FastAPI(title="TOEIC Recorder API")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("toeic-recorder")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://phanthanhthuyet.github.io"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_SIZE = 25 * 1024 * 1024

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

ALLOWED_AUDIO_TYPES = {
    "audio/mp4",
    "audio/m4a",
    "audio/webm",
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "application/octet-stream"
}

# =========================
# TOEIC PROMPT
# =========================

PROMPT = """
Bạn là trợ lý chuyên giải đề luyện nghe TOEIC.

Hãy nghe toàn bộ audio và thực hiện:

1. Nhận diện nội dung tiếng Anh.
2. Xác định câu hỏi theo đúng thứ tự xuất hiện.
3. Chọn đáp án A, B, C hoặc D nếu có đủ dữ liệu.
4. Không tự bịa câu hỏi hoặc đáp án.
5. Nếu không nghe rõ hoặc không đủ dữ liệu, ghi ?.
6. Giữ nguyên thứ tự câu hỏi.
7. Không tự suy đoán số câu nếu không xác định được.

Đặc biệt:
- Part 1: Mô tả hình ảnh nếu audio có câu hỏi tương ứng.
- Part 2: Chọn phản hồi phù hợp với câu hỏi.
- Part 3 và Part 4: Dựa vào hội thoại hoặc bài nói và các câu hỏi.
- Part 5, 6, 7: Nếu audio không chứa nội dung cần thiết thì không tự tạo đáp án.

Định dạng trả lời:

TRANSCRIPT:
Nội dung nghe được.

ANSWERS:
1. A
2. C
3. ?

EXPLANATION:
Giải thích ngắn gọn nếu xác định được.

Nếu audio chỉ chứa bài nghe mà không có câu hỏi,
hãy thông báo chưa đủ dữ liệu để chọn đáp án.
"""

# =========================
# GEMINI PROCESSING
# =========================

def analyze_audio(audio_path: str, mime_type: str):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Chưa cấu hình GEMINI_API_KEY trên Render."
        )

    client = genai.Client(api_key=api_key)

    uploaded = client.files.upload(
        file=audio_path,
        config={
            "mime_type": mime_type
        }
    )

    try:
        result = client.interactions.create(
            model=MODEL_NAME,
            input=[
                {
                    "type": "text",
                    "text": PROMPT
                },
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": uploaded.mime_type
                }
            ]
        )

        return result.output_text or "AI không trả về nội dung."

    finally:
        try:
            client.files.delete(
                name=uploaded.name
            )
        except Exception as error:
            logger.warning(
                "Không xóa được file Gemini: %s",
                error
            )

# =========================
# HOME
# =========================

@app.get("/")
def home():

    return {
        "status": "online",
        "message": "TOEIC Recorder API is running",
        "version": "2.0"
    }

# =========================
# HEALTH CHECK
# =========================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "ai_configured": bool(
            os.getenv("GEMINI_API_KEY")
        ),
        "model": MODEL_NAME
    }

# =========================
# UPLOAD AND ANALYZE
# =========================

@app.post("/upload")
async def upload_audio(
    file: UploadFile = File(...)
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Missing filename"
        )

    mime_type = (
        file.content_type or ""
    ).lower()

    if mime_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type: {mime_type}"
        )

    data = await file.read(MAX_SIZE + 1)

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty"
        )

    if len(data) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Audio file exceeds 25 MB"
        )

    suffix = Path(file.filename).suffix or ".audio"

    if mime_type == "application/octet-stream":
        if suffix.lower() in [".m4a", ".mp4"]:
            mime_type = "audio/mp4"
        elif suffix.lower() == ".wav":
            mime_type = "audio/wav"
        elif suffix.lower() == ".mp3":
            mime_type = "audio/mpeg"
        else:
            mime_type = "audio/webm"

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp.write(data)
            temp_path = temp.name

        logger.info(
            "Received audio: %s (%s bytes)",
            file.filename,
            len(data)
        )

        ai_result = await run_in_threadpool(
            analyze_audio,
            temp_path,
            mime_type
        )

        return {
            "success": True,
            "filename": file.filename,
            "size_bytes": len(data),
            "uploaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "ai_model": MODEL_NAME,
            "ai_result": ai_result
        }

    except Exception as error:

        logger.exception(
            "Audio processing failed"
        )

        raise HTTPException(
            status_code=502,
            detail=f"AI processing failed: {str(error)[:500]}"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
