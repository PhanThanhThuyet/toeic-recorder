
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from google import genai
from pathlib import Path
from datetime import datetime, timezone
import tempfile
import os

app = FastAPI(title="TOEIC Recorder API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_SIZE = 25 * 1024 * 1024
MODEL_NAME = "gemini-helium"

PROMPT = """
Bạn là trợ lý giải bài luyện nghe TOEIC.

Hãy nghe toàn bộ audio và thực hiện:

1. Nhận diện nội dung tiếng Anh trong audio.
2. Xác định các câu hỏi TOEIC và thứ tự xuất hiện.
3. Nếu audio có câu hỏi và đáp án lựa chọn, hãy chọn đáp án phù hợp.
4. Trả lời theo đúng thứ tự câu hỏi.
5. Nếu không đủ dữ liệu hoặc không nghe rõ, ghi ?.
6. Tuyệt đối không tự bịa câu hỏi hoặc đáp án.
7. Không tự đánh số câu nếu không xác định được thứ tự.

Định dạng kết quả:

TRANSCRIPT:
Nội dung nghe được, nếu có thể.

ANSWERS:
1. A
2. C
3. ?
...

EXPLANATION:
Giải thích ngắn gọn cho những câu có thể xác định.

Nếu audio chỉ có đoạn hội thoại hoặc bài nói mà chưa có câu hỏi,
hãy ghi rõ chưa đủ dữ liệu để chọn đáp án.
"""


def analyze_audio(audio_path: str, mime_type: str):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("Server chưa cấu hình GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)

    uploaded = client.files.upload(
        file=audio_path,
        config={"mime_type": mime_type}
    )

    try:
        result = client.interactions.create(
            model=MODEL_NAME,
            input=[
                {"type": "text", "text": PROMPT},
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
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "TOEIC Recorder API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_configured": bool(os.getenv("GEMINI_API_KEY"))
    }


@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "Missing filename")

    data = await file.read(MAX_SIZE + 1)

    if not data:
        raise HTTPException(400, "Audio file is empty")

    if len(data) > MAX_SIZE:
        raise HTTPException(413, "Audio file is too large")

    mime_type = (file.content_type or "").lower()

    if mime_type not in [
        "audio/mp4",
        "audio/m4a",
        "audio/webm",
        "audio/mpeg",
        "audio/wav",
        "audio/x-wav",
        "application/octet-stream"
    ]:
        raise HTTPException(415, "Unsupported audio format")

    suffix = Path(file.filename).suffix or ".audio"

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:
            temp.write(data)
            temp_path = temp.name

        if mime_type == "application/octet-stream":
            mime_type = "audio/mp4" if suffix.lower() in [
                ".m4a", ".mp4"
            ] else "audio/webm"

        ai_result = await run_in_threadpool(
            analyze_audio,
            temp_path,
            mime_type
        )

        return {
            "success": True,
            "filename": file.filename,
            "size_bytes": len(data),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "ai_model": MODEL_NAME,
            "ai_result": ai_result
        }

    except Exception as error:
        raise HTTPException(
            502,
            f"AI processing failed: {str(error)[:500]}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
