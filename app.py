import os
import logging
import tempfile
import threading
import uuid
from pathlib import Path
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from google import genai

app = FastAPI(title="TOEIC Recorder API", version="2.2")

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
JOB_TTL_HOURS = 6

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

ALLOWED_AUDIO_TYPES = {
    "audio/mp4",
    "audio/m4a",
    "audio/webm",
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "application/octet-stream",
}

jobs = {}
jobs_lock = threading.Lock()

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


def utc_now():
    return datetime.now(timezone.utc)


def iso_now():
    return utc_now().isoformat()


def cleanup_old_jobs():
    cutoff = utc_now() - timedelta(hours=JOB_TTL_HOURS)

    with jobs_lock:
        expired = []

        for job_id, job in jobs.items():
            if job.get("status") in ("queued", "processing"):
                continue

            try:
                created = datetime.fromisoformat(job["uploaded_at"])
            except (KeyError, TypeError, ValueError):
                created = cutoff - timedelta(seconds=1)

            if created < cutoff:
                expired.append(job_id)

        for job_id in expired:
            jobs.pop(job_id, None)


def map_mime_type(original_mime: str, suffix: str) -> str:
    mime_type = original_mime

    if mime_type == "application/octet-stream":
        if suffix in (".m4a", ".mp4"):
            mime_type = "audio/mp4"
        elif suffix == ".wav":
            mime_type = "audio/wav"
        elif suffix == ".mp3":
            mime_type = "audio/mpeg"
        else:
            mime_type = "audio/webm"

    return mime_type


def analyze_audio(audio_path: str, mime_type: str):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("Render chưa cấu hình GEMINI_API_KEY.")

    client = genai.Client(api_key=api_key)
    uploaded_file = None

    try:
        logger.info("Uploading audio to Gemini. Model: %s", MODEL_NAME)

        uploaded_file = client.files.upload(
            file=audio_path,
            config={"mime_type": mime_type}
        )

        logger.info("Gemini file uploaded successfully.")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[PROMPT, uploaded_file],
        )

        result_text = response.text

        if not result_text:
            raise RuntimeError("Gemini không trả về nội dung.")

        logger.info("Gemini analysis completed.")
        return result_text

    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
                logger.info("Temporary Gemini file deleted.")
            except Exception:
                logger.warning("Could not delete temporary Gemini file.")

        try:
            client.close()
        except Exception:
            pass


def process_audio_job(job_id: str, audio_path: str, mime_type: str):
    with jobs_lock:
        job = jobs.get(job_id)

        if not job:
            try:
                os.remove(audio_path)
            except OSError:
                pass
            return

        job["status"] = "processing"
        job["started_at"] = iso_now()

    logger.info("Started background job %s", job_id)

    try:
        ai_result = analyze_audio(audio_path, mime_type)

        with jobs_lock:
            job = jobs.get(job_id)

            if job:
                job["status"] = "completed"
                job["ai_result"] = ai_result
                job["finished_at"] = iso_now()

        logger.info("Background job %s completed", job_id)

    except Exception:
        logger.exception("Background job %s failed", job_id)

        with jobs_lock:
            job = jobs.get(job_id)

            if job:
                job["status"] = "failed"
                job["error"] = (
                    "Gemini không xử lý được audio. "
                    "Hãy kiểm tra Render Logs."
                )
                job["finished_at"] = iso_now()

    finally:
        try:
            os.remove(audio_path)
        except OSError:
            logger.warning(
                "Could not remove temporary audio file for job %s",
                job_id
            )


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "TOEIC Recorder API is running",
        "version": "2.2"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_configured": bool(os.getenv("GEMINI_API_KEY")),
        "model": MODEL_NAME,
        "version": "2.2",
        "job_storage": "in-memory"
    }


@app.post("/upload", status_code=202)
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Missing filename."
        )

    original_mime = (
        (file.content_type or "")
        .lower()
        .split(";")[0]
        .strip()
    )

    if original_mime not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type: {original_mime}"
        )

    suffix = Path(file.filename).suffix.lower()
    mime_type = map_mime_type(original_mime, suffix)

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

    if not suffix:
        suffix = {
            "audio/mp4": ".m4a",
            "audio/m4a": ".m4a",
            "audio/webm": ".webm",
            "audio/mpeg": ".mp3",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
        }.get(mime_type, ".audio")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:
            temp.write(data)
            temp_path = temp.name

        cleanup_old_jobs()

        job_id = uuid.uuid4().hex
        uploaded_at = iso_now()

        with jobs_lock:
            jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "filename": file.filename,
                "size_bytes": len(data),
                "uploaded_at": uploaded_at,
                "ai_model": MODEL_NAME,
                "ai_result": None,
                "error": None,
            }

        logger.info(
            "Received audio for job %s: %s | %s bytes | %s",
            job_id,
            file.filename,
            len(data),
            mime_type
        )

        background_tasks.add_task(
            process_audio_job,
            job_id,
            temp_path,
            mime_type
        )

        temp_path = None

        return JSONResponse(
            status_code=202,
            content={
                "success": True,
                "job_id": job_id,
                "status": "queued",
                "filename": file.filename,
                "size_bytes": len(data),
                "uploaded_at": uploaded_at,
                "ai_model": MODEL_NAME,
            }
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Could not queue uploaded audio")

        raise HTTPException(
            status_code=500,
            detail="Could not queue audio for processing."
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning(
                    "Could not remove unqueued temporary audio file"
                )


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

        if not job:
            raise HTTPException(
                status_code=404,
                detail="Job not found or expired."
            )

        result = dict(job)

    return {
        "success": True,
        **result
    }
