# YouTube Transcript API

A FastAPI service that accepts a YouTube URL and returns a **speaker-attributed JSON transcript** — ready to feed into an LLM for summarisation.

**Pipeline:** `yt-dlp` → `WhisperX large-v2` (transcription + word alignment) → `pyannote/speaker-diarization-3.1` (audio-based speaker separation) → heuristic name mapping → JSON

---

## Quick start

```bash
# 1. Clone & install
git clone https://github.com/ks221-oss/youtube-transcript-api
cd youtube-transcript-api
pip install -r requirements.txt

# 2. Set your HuggingFace token
cp .env.example .env
# Edit .env and add your HF_TOKEN
#   → Free account: https://huggingface.co
#   → Accept licences:
#       https://huggingface.co/pyannote/speaker-diarization-3.1
#       https://huggingface.co/pyannote/segmentation-3.0
#   → Generate token: https://huggingface.co/settings/tokens

# 3. Run
HF_TOKEN=hf_... uvicorn main:app --reload
# or with .env loaded:
source .env && uvicorn main:app --reload
```

API docs auto-generated at **http://localhost:8000/docs**

---

## Endpoint

### `POST /transcribe`

```json
{
  "url": "https://www.youtube.com/watch?v=cFNI2FORAc0",
  "num_speakers": 4,
  "language": "en"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `url` | string | ✅ | Any YouTube URL |
| `num_speakers` | int | ❌ | Known speaker count — improves diarization accuracy |
| `language` | string | ❌ | Audio language (default: `"en"`) |

### Response

```json
{
  "video_id": "cFNI2FORAc0",
  "title": "Satya Nadella on AI...",
  "duration_seconds": 2498,
  "num_speakers_detected": 4,
  "word_count": 6739,
  "turns": [
    {
      "speaker": "Guest",
      "start": 53.4,
      "end": 61.2,
      "timestamp": "00:53",
      "text": "No, thank you so much and it's great to be with both of you."
    },
    {
      "speaker": "Sarah Guo",
      "start": 61.5,
      "end": 74.1,
      "timestamp": "01:01",
      "text": "So you're just talking about these amazing announcements..."
    }
  ],
  "message": "ok"
}
```

**Speaker labels:**
- If name references are detected in the audio → named labels (`Sarah Guo`, `Elad Gil`, etc.)
- Otherwise → `Guest` (the person answering questions) and `Host 1`, `Host 2` …

---

## Using the output with an LLM

The JSON `turns` array is designed for LLM summarisation. Example prompt:

```python
import json, anthropic

transcript = requests.post("http://localhost:8000/transcribe",
    json={"url": "https://youtube.com/watch?v=..."}).json()

turns_text = "\n".join(
    f"[{t['timestamp']}] {t['speaker']}: {t['text']}"
    for t in transcript["turns"]
)

client = anthropic.Anthropic()
response = client.messages.create(
    model="claude-opus-4-5",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": f"Summarise this podcast transcript by speaker:\n\n{turns_text}"
    }]
)
print(response.content[0].text)
```

---

## Requirements

- Python 3.10+
- `ffmpeg` — install via `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux)
  - Alternatively, `imageio-ffmpeg` is included as an automatic fallback
- HuggingFace account + accepted licences (see Quick start)
- ~4 GB disk for model cache (downloaded once on first run)

### Hardware note

- **CPU**: Works, but slow — ~10–15 min for a 40-min podcast
- **GPU (CUDA/MPS)**: Set `device="cuda"` or `device="mps"` in `transcribe_youtube()` — reduces to ~2–3 min

---

## How it works

| Step | Tool | Detail |
|---|---|---|
| Download | yt-dlp | Best-quality audio, converted to mp3 |
| Transcribe | WhisperX large-v2 | OpenAI Whisper with word-level timestamps |
| Align | wav2vec2 | Pins every word to ±50ms accuracy |
| Diarize | pyannote 3.1 | Audio embeddings → speaker clusters |
| Name map | Heuristics | Name mentions + domain signals → real names |

---

## Accuracy (benchmarked on 41-min podcast, 4 speakers)

| Metric | Score |
|---|---|
| Word accuracy | ~90–94% |
| Speaker attribution | ~75–80% |
| Guest detection | ~92% |
| Elad Gil (rare speaker) | ~70% |
