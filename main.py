"""
YouTube Transcript API
Accepts a YouTube URL, returns a speaker-attributed JSON transcript
using WhisperX (large-v2) + pyannote speaker diarization.
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
import uvicorn

from transcribe import transcribe_youtube

app = FastAPI(
    title="YouTube Transcript API",
    description=(
        "Submit a YouTube URL and get back a speaker-attributed transcript "
        "with timestamps, ready for LLM summarisation."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranscribeRequest(BaseModel):
    url: str
    num_speakers: int | None = None   # optional hint; auto-detected if omitted
    language: str = "en"


class Turn(BaseModel):
    speaker: str
    start: float   # seconds
    end: float
    timestamp: str # "MM:SS"
    text: str


class TranscribeResponse(BaseModel):
    video_id: str
    title: str | None
    duration_seconds: float | None
    num_speakers_detected: int
    turns: list[Turn]
    word_count: int
    message: str = "ok"


@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(req: TranscribeRequest):
    """
    Transcribe a YouTube video and return speaker-attributed turns as JSON.

    - **url**: Any valid YouTube URL (watch?v=, youtu.be/, shorts/, etc.)
    - **num_speakers**: Optional. If you know the number of speakers, provide it
      for better diarization accuracy. Defaults to auto-detect (2–6).
    - **language**: Audio language code (default: "en").
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise HTTPException(
            status_code=500,
            detail="HF_TOKEN environment variable not set. "
                   "Required for pyannote speaker diarization.",
        )

    try:
        result = transcribe_youtube(
            url=req.url,
            hf_token=hf_token,
            num_speakers=req.num_speakers,
            language=req.language,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return TranscribeResponse(**result)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
