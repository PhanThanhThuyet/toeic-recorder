
import os
import logging
import tempfile
from pathlib import Path
from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from google import genai


# ==========================================
# CONFIG
# ==========================================

app = FastAPI(
    title="TOEIC Recorder API",
    version="2.1"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("toeic-recorder")

FRONTEND_ORIGIN = "https://phanthanhthuyet.github.io"

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_methods=["GET", "POST", "OPTIONS"],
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
    "application/octet-stream",
}


# ==========================================
# TOEIC PROMPT
# ==========================================

PROMPT = """
Bạn là trợ lý chuyên phân tích bài luyện nghe TOEIC.

NHIỆM VỤ:

1. Nghe toàn bộ audio.
2. Chép lại nội dung tiếng Anh nghe được.
3. Xác định các câu hỏi theo đúng thứ tự xuất hiện.
4. Chọn đáp án A, B, C hoặc D khi có đủ dữ liệu.
5. Nếu không đủ dữ liệu, ghi dấu ?.
6. Không tự bịa câu hỏi, số câu hoặc đáp án.
7. Không được nhầm nội dung hội thoại với câu hỏi.
8. Giữ nguyên thứ tự xuất hiện trong audio.

LƯU Ý THEO PART:

- Part 1: Nếu chỉ có audio mà không có hình ảnh,
  không được tự suy đoán hình ảnh.
- Part 2: Chọn phản hồi phù hợp nếu nghe rõ câu hỏi
  và các lựa chọn được phát trong audio.
- Part 3 và Part 4: Phân tích hội thoại/bài nói.
  Nếu câu hỏi hoặc lựa chọn không có trong audio,
  hãy ghi rõ chưa đủ dữ liệu.
- Part 5, 6, 7: Không tự tạo đáp án nếu audio
  không chứa nội dung cần thiết.

ĐỊNH DẠNG:

TRANSCRIPT:
Nội dung tiếng Anh nghe được.

ANSWERS:
1. A
2. C
3. ?

UNSURE:
Liệt kê câu chưa đủ dữ liệu hoặc không nghe rõ.

EXPLANATION:
Giải thích ngắn gọn cho các câu xác định được.

Nếu audio không chứa câu hỏi, hãy thông báo:
"Chưa đủ dữ liệu để xác định đáp án."
"""


# ==========================================
# GEMINI PROCESSING
# ==========================================

def analyze_audio(audio_path: str, mime_type: str):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Render chưa cấu hình GEMINI_API_KEY."
        )

    client = genai.Client(api_key=api_key)
    uploaded_file = None

    try:
        logger.info(
            "Uploading audio to Gemini. Model: %s",
            MODEL_NAME
        )

        uploaded_file = client.files.upload(
            file=audio_path,
            config={
                "mime_type": mime_type
            }
        )

        logger.info(
            "Gemini file uploaded successfully."
        )

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                PROMPT,
                uploaded_file
            ],
        )

        result_text = response.text

        if not result_text:
            raise RuntimeError(
                "Gemini không trả về nội dung."
            )

        logger.info(
            "Gemini analysis completed."
        )

        return result_text

    finally:

        if uploaded_file is not None:
            try:
                client.files.delete(
                    name=uploaded_file.name
                )
                logger.info(
                    "Temporary Gemini file deleted."
                )
            except Exception:
                logger.warning(
                    "Could not delete temporary Gemini file."
                )

        try:
            client.close()
        except Exception:
            pass


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "status": "online",
        "message": "TOEIC Recorder API is running",
        "version": "2.1"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "ai_configured": bool(
            os.getenv("GEMINI_API_KEY")
        ),
        "model": MODEL_NAME,
        "version": "2.1"
    }


# ==========================================
# AUDIO UPLOAD AND AI ANALYSIS
# ==========================================

@app.post("/upload")
async def upload_audio(
    file: UploadFile = File(...)
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Missing filename."
        )

    original_mime = (
        file.content_type or ""
    ).lower().split(";")[0].strip()

    if original_mime not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type: {original_mime}"
        )

    suffix = Path(file.filename).suffix.lower()

    mime_type = original_mime

    if mime_type == "application/octet-stream":

        if suffix in [".m4a", ".mp4"]:
            mime_type = "audio/mp4"

        elif suffix == ".wav":
            mime_type = "audio/wav"

        elif suffix == ".mp3":
            mime_type = "audio/mpeg"

        else:
            mime_type = "audio/webm"

    data = await file.read(MAX_SIZE + 1)

    await file.close()

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty."
        )

    if len(data) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Audio file exceeds 25 MB."
        )

    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="AI service is not configured."
        )

    temp_path = None

    try:

        if not suffix:
            suffix = {
                "audio/mp4": ".m4a",
                "audio/m4a": ".m4a",
                "audio/webm": ".webm",
                "audio/mpeg": ".mp3",
                "audio/wav": ".wav",
                "audio/x-wav": ".wav",
            }.get(mime_type, ".audio")

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp.write(data)
            temp_path = temp.name

        logger.info(
            "Received audio: %s | %s bytes | %s",
            file.filename,
            len(data),
            mime_type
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

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Audio processing failed."
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "AI processing failed: "
                + str(error)[:500]
            )
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning(
                    "Could not remove temporary audio file."
                )
