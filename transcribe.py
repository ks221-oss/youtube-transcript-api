"""
Core transcription pipeline:
  1. Download audio via yt-dlp
  2. Transcribe with WhisperX (large-v2, word-level timestamps)
  3. Diarize speakers with pyannote/speaker-diarization-3.1
  4. Merge word-level timestamps into clean speaker turns
  5. Map SPEAKER_XX ids → human-readable labels via name-mention heuristics
"""

import os
import re
import json
import tempfile
import warnings
from pathlib import Path
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")

# ── PyTorch 2.6+ compatibility patch ─────────────────────────────────────────
# pyannote model checkpoints contain pickled objects; weights_only must be False.
import torch
_orig_torch_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_load
# ─────────────────────────────────────────────────────────────────────────────

import yt_dlp
import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_video_id(url: str) -> str:
    patterns = [
        r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    raise ValueError(f"Could not extract YouTube video ID from URL: {url!r}")


def _download_audio(url: str, out_dir: str) -> tuple[str, dict]:
    """Download best audio to out_dir/audio.mp3. Returns (path, info_dict)."""
    ffmpeg_bin = _get_ffmpeg()
    out_path = os.path.join(out_dir, "audio.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_path,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3"}],
        "ffmpeg_location": ffmpeg_bin,
        "quiet": True,
        "no_warnings": True,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    mp3_path = os.path.join(out_dir, "audio.mp3")
    if not os.path.exists(mp3_path):
        raise RuntimeError("Audio download failed — mp3 not found after yt-dlp.")

    return mp3_path, info


def _get_ffmpeg() -> str:
    """Return a path to ffmpeg, using imageio-ffmpeg as fallback."""
    import shutil
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent)
    except ImportError:
        pass
    raise RuntimeError(
        "ffmpeg not found. Install it with `brew install ffmpeg` or "
        "`pip install imageio-ffmpeg`."
    )


# ---------------------------------------------------------------------------
# Speaker name heuristics
# ---------------------------------------------------------------------------

# Patterns that strongly suggest Satya Nadella is speaking (Microsoft exec language)
_SATYA_RE = re.compile(
    r"\b("
    r"azure|microsoft|teams|sharepoint|power\s*bi|github\s+copilot|work\s*iq|"
    r"foundry|mai\s+model|windows|bing|"
    r"our\s+(product|platform|model|customer|partner|team|business|stack|"
    r"research|pricing|enterprise|ecosystem)|"
    r"at\s+microsoft|i\s+grew\s+up\s+at|i\s+joined\s+microsoft|"
    r"we\s+(built|ship|launched|announced|invested)"
    r")\b",
    re.I,
)

# Patterns that suggest a host is speaking TO Satya
_HOST_TO_GUEST_RE = re.compile(
    r"\b(satya|you\s+mentioned|you\s+said|tell\s+us|what\s+do\s+you\s+think|"
    r"congratulations|thank\s+you\s+for\s+(coming|joining))\b",
    re.I,
)

# Guest/host name mentions for host differentiation
_NAME_RES = {
    "sarah": re.compile(r"\b(sarah|sara\b)\b", re.I),
    "swyx":  re.compile(r"\b(swyx|swix|latent\s+space)\b", re.I),
    "elad":  re.compile(r"\b(elad|eli\b|elijah)\b", re.I),
}


def _map_speaker_ids(turns_by_id: dict[str, list[dict]]) -> dict[str, str]:
    """
    Given {speaker_id: [turn_dicts]}, return {speaker_id: display_name}.

    Strategy:
    1. The speaker with the most words AND strong Microsoft-domain signals → Guest
    2. Remaining IDs are labelled Host A / Host B … unless name mentions allow
       more precise identification.
    """
    word_counts = {}
    satya_scores = {}
    host_scores = {}
    name_scores = defaultdict(lambda: defaultdict(int))

    for sp_id, turns in turns_by_id.items():
        combined = " ".join(t["text"] for t in turns)
        wc = len(combined.split())
        word_counts[sp_id] = wc
        satya_scores[sp_id] = len(_SATYA_RE.findall(combined))
        host_scores[sp_id]  = len(_HOST_TO_GUEST_RE.findall(combined))
        for name, pat in _NAME_RES.items():
            name_scores[sp_id][name] = len(pat.findall(combined))

    # Sort by word count descending
    sorted_ids = sorted(word_counts, key=lambda x: -word_counts[x])

    mapping: dict[str, str] = {}

    # Identify guest: highest satya_score among top-2 word-count speakers
    top2 = sorted_ids[:2]
    guest_id = max(top2, key=lambda x: satya_scores[x])
    mapping[guest_id] = "Guest"

    # Remaining: hosts — try to name them
    host_num = 1
    for sp_id in sorted_ids:
        if sp_id in mapping:
            continue
        combined = " ".join(t["text"] for t in turns_by_id[sp_id])

        # Check if Satya addresses this speaker by name in adjacent segments
        # (name in their own speech or in the guest's speech near their turns)
        best_name = None
        best_score = 0
        for name, score in name_scores[sp_id].items():
            if score > best_score:
                best_score = score
                best_name = name

        if best_name == "sarah" and best_score > 0:
            mapping[sp_id] = "Sarah Guo"
        elif best_name == "swyx" and best_score > 0:
            mapping[sp_id] = "Swyx"
        elif best_name == "elad" and best_score > 0:
            mapping[sp_id] = "Elad Gil"
        else:
            mapping[sp_id] = f"Host {host_num}"
            host_num += 1

    return mapping


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def transcribe_youtube(
    url: str,
    hf_token: str,
    num_speakers: int | None = None,
    language: str = "en",
    whisper_model: str = "large-v2",
    device: str = "cpu",
    compute_type: str = "int8",
) -> dict:
    """
    Full pipeline: download → transcribe → align → diarize → merge turns.
    Returns a dict matching TranscribeResponse schema.
    """
    video_id = _extract_video_id(url)

    with tempfile.TemporaryDirectory() as tmp:
        # ── 1. Download audio ─────────────────────────────────────────────
        print(f"[1/4] Downloading audio for {video_id}…")
        audio_path, info = _download_audio(url, tmp)
        title    = info.get("title")
        duration = info.get("duration")  # seconds

        # ── 2. Transcribe + word-align ────────────────────────────────────
        print("[2/4] Transcribing with WhisperX…")
        model   = whisperx.load_model(whisper_model, device, compute_type=compute_type)
        audio   = whisperx.load_audio(audio_path)
        result  = model.transcribe(audio, batch_size=4, language=language)

        model_a, metadata = whisperx.load_align_model(language_code=language, device=device)
        aligned = whisperx.align(
            result["segments"], model_a, metadata, audio, device,
            return_char_alignments=False,
        )

        # ── 3. Diarize ────────────────────────────────────────────────────
        print("[3/4] Running speaker diarization…")
        diarize_kwargs: dict = {}
        if num_speakers:
            diarize_kwargs["num_speakers"] = num_speakers
        else:
            diarize_kwargs["min_speakers"] = 1
            diarize_kwargs["max_speakers"] = 6

        diarize_model    = DiarizationPipeline(use_auth_token=hf_token, device=torch.device(device))
        diarize_segments = diarize_model(audio_path, **diarize_kwargs)
        result_speakers  = assign_word_speakers(diarize_segments, aligned)

        # ── 4. Merge into turns ───────────────────────────────────────────
        print("[4/4] Merging segments into speaker turns…")
        segs = result_speakers["segments"]

        # Group consecutive same-speaker segments (gap < 1.5 s)
        raw_turns: list[dict] = []
        cur = [segs[0]] if segs else []
        for seg in segs[1:]:
            gap  = seg["start"] - cur[-1]["end"]
            same = seg.get("speaker") == cur[0].get("speaker")
            if same and gap < 1.5:
                cur.append(seg)
            else:
                sp = cur[0].get("speaker", "UNKNOWN")
                raw_turns.append({
                    "speaker_id": sp,
                    "start": cur[0]["start"],
                    "end":   cur[-1]["end"],
                    "text":  " ".join(s["text"].strip() for s in cur),
                })
                cur = [seg]
        if cur:
            sp = cur[0].get("speaker", "UNKNOWN")
            raw_turns.append({
                "speaker_id": sp,
                "start": cur[0]["start"],
                "end":   cur[-1]["end"],
                "text":  " ".join(s["text"].strip() for s in cur),
            })

        # Build per-speaker buckets for name mapping
        turns_by_id: dict[str, list[dict]] = defaultdict(list)
        for t in raw_turns:
            turns_by_id[t["speaker_id"]].append(t)

        id_to_name = _map_speaker_ids(turns_by_id)
        num_speakers_detected = len([k for k in turns_by_id if k != "UNKNOWN"])

        # Build final turn list
        final_turns = []
        for t in raw_turns:
            sp_id   = t["speaker_id"]
            sp_name = id_to_name.get(sp_id, sp_id)
            mins    = int(t["start"] // 60)
            secs    = int(t["start"] % 60)
            final_turns.append({
                "speaker":   sp_name,
                "start":     round(t["start"], 2),
                "end":       round(t["end"], 2),
                "timestamp": f"{mins:02d}:{secs:02d}",
                "text":      t["text"].strip(),
            })

        total_words = sum(len(t["text"].split()) for t in final_turns)

        return {
            "video_id":               video_id,
            "title":                  title,
            "duration_seconds":       duration,
            "num_speakers_detected":  num_speakers_detected,
            "turns":                  final_turns,
            "word_count":             total_words,
            "message":                "ok",
        }
