"""SpeechLab AI - main FastAPI application.

Coordinates upload/analysis, recording persistence, on-demand plots,
spoken-question ASR, prediction caching, grounded chat, LLM explanations,
and optional TTS. External ASR/TTS dependencies must be configured separately.
"""


from pathlib import Path

from uuid import uuid4

from threading import Lock

import io

import json
import urllib.request
import urllib.error
import socket

import logging

import re


import librosa

import numpy as np

import soundfile as sf


from fastapi import (

    FastAPI,

    File,

    UploadFile,

    HTTPException,

)

from fastapi.responses import (

    HTMLResponse,

    StreamingResponse,

    Response,

)

from fastapi.staticfiles import StaticFiles

from fastapi.concurrency import run_in_threadpool

from pydantic import BaseModel, Field


from .voice.personality import answer as spoken_answer, style as voice_style

from .voice.tts import synthesize_wav

from .chat import respond

from .llm import explain

from .acoustics.features import analyze

from .acoustics.plots import make_plot

from .predictions.router import (

    get_prediction_context,

    requested_predictions,

)


# ==========================================

# Configuration

# ==========================================


# Resolve the project root from this module location, independent of the current working directory.
ROOT = Path(__file__).resolve().parents[1]


# Store processed WAV recordings on disk so they can be reused for later questions and plots.
RECORDINGS = ROOT / "recordings"

RECORDINGS.mkdir(parents=True, exist_ok=True)


# Directory containing the browser interface and static assets.
FRONTEND = ROOT / "frontend"


# Upload limits: 20 MB maximum file size, 120 seconds maximum duration, 16 kHz target sampling rate.
MAX_FILE_BYTES = 20_000_000

MAX_DURATION_SECONDS = 120

TARGET_SAMPLE_RATE = 16000


# Accept only 32 lowercase hexadecimal characters as recording IDs (UUID4 hex format).
RECORDING_ID_PATTERN = re.compile(

    r"^[0-9a-f]{32}$"

)


logger = logging.getLogger("speechlab")


# Initialize the primary HTTP application; automatic API documentation is available at /docs.
app = FastAPI(title="SpeechLab AI")


# ==========================================

# In-memory caches

# ==========================================


# In-memory cache of acoustic features indexed by recording ID; cleared when the process restarts.
FEATURE_CACHE = {}

# Store model inference results separately per recording to avoid repeated model execution.
PREDICTION_CACHE = {}


# Thread locks protect shared dictionaries from simultaneous accesses.
CACHE_LOCK = Lock()

PREDICTION_LOCK = Lock()


# ==========================================

# Static files

# ==========================================


# Expose frontend assets at /static. The frontend directory must exist at startup.
app.mount(

    "/static",

    StaticFiles(directory=FRONTEND),

    name="static",

)


# ==========================================

# Homepage

# ==========================================


# Serve the single-page web interface.
@app.get("/", response_class=HTMLResponse)

def home():

    return (

        FRONTEND / "index.html"

    ).read_text(encoding="utf-8")


# ==========================================

# Recording helpers

# ==========================================


# Reject malformed recording IDs before constructing filesystem paths.
def validate_recording_id(recording_id: str):

    if not RECORDING_ID_PATTERN.fullmatch(recording_id):

        raise HTTPException(

            status_code=400,

            detail="Invalid recording ID",

        )


# Resolve the stored WAV file and return HTTP 404 when the recording is absent.
def recording_path(recording_id: str) -> Path:

    validate_recording_id(recording_id)


    path = RECORDINGS / f"{recording_id}.wav"


    if not path.is_file():

        raise HTTPException(

            status_code=404,

            detail="Recording not found",

        )


    return path


# ==========================================

# Audio processing

# ==========================================


# Decode uploaded audio, validate it, convert to mono, resample to 16 kHz, and compute features.
def process_audio(data: bytes):

    try:

        audio, sr = sf.read(

            io.BytesIO(data),

            always_2d=True,

            dtype="float32",

        )


    except Exception as exc:

        raise ValueError(

            "Unable to decode audio. "

            "Please upload WAV or FLAC."

        ) from exc


    if sr <= 0 or len(audio) == 0:

        raise ValueError(

            "Audio is empty or invalid."

        )


    duration = len(audio) / sr


    if duration > MAX_DURATION_SECONDS:

        raise ValueError(

            f"Audio must not exceed "

            f"{MAX_DURATION_SECONDS} seconds."

        )


    # Convert multichannel audio to mono.

    # Average audio channels to obtain a single mono waveform.
    audio = audio.mean(axis=1)


    # Reject NaN and infinite audio samples before feature extraction.
    if not np.all(np.isfinite(audio)):

        raise ValueError(

            "Audio contains invalid samples."

        )


    if sr != TARGET_SAMPLE_RATE:

        audio = librosa.resample(

            audio,

            orig_sr=sr,

            target_sr=TARGET_SAMPLE_RATE,

        )

        sr = TARGET_SAMPLE_RATE


    # Delegate F0, formants, RMS, and duration measurement to the acoustics module.
    features = analyze(audio, sr)


    return audio, sr, features


# Return cached measurements when possible; otherwise recompute from the stored recording.
def get_features(recording_id: str, path: Path):

    with CACHE_LOCK:

        cached = FEATURE_CACHE.get(recording_id)


    if cached is not None:

        return cached


    audio, sr = sf.read(path)


    features = analyze(audio, sr)


    with CACHE_LOCK:

        FEATURE_CACHE[recording_id] = features


    return features


# ==========================================

# Prediction processing

# ==========================================


# Detect requested prediction types, synchronize model inference, and reuse per-recording results.
def get_cached_predictions(

    recording_id: str,

    question: str,

    path: Path,

):

    """

    Run only requested prediction models.


    The router handles individual model errors

    and caches successful results.


    A lock prevents concurrent inference

    through this prediction pipeline.

    """


    if not requested_predictions(question):

        return {}


    with PREDICTION_LOCK:

        cache = PREDICTION_CACHE.setdefault(

            recording_id,

            {},

        )


        return get_prediction_context(

            question=question,

            audio_path=path,

            cache=cache,

        )


# ==========================================

# Audio upload and analysis

# ==========================================


# POST /analyze: accept a recording, validate and process it, and return its new recording ID.
@app.post("/analyze")

async def analyze_audio(

    file: UploadFile = File(...)

):

    # Read at most one byte above the configured size limit to detect oversized uploads.
    data = await file.read(

        MAX_FILE_BYTES + 1

    )


    if len(data) > MAX_FILE_BYTES:

        raise HTTPException(

            status_code=413,

            detail="Audio file exceeds 20 MB.",

        )


    if not data:

        raise HTTPException(

            status_code=400,

            detail="Audio file is empty.",

        )


    try:

        audio, sr, features = (

            await run_in_threadpool(

                process_audio,

                data,

            )

        )


    except ValueError as exc:

        raise HTTPException(

            status_code=400,

            detail=str(exc),

        )


    # Generate an unpredictable recording identifier for subsequent /chat and /plots requests.
    recording_id = uuid4().hex

    path = RECORDINGS / f"{recording_id}.wav"


    await run_in_threadpool(

        sf.write,

        path,

        audio,

        sr,

    )


    with CACHE_LOCK:

        FEATURE_CACHE[recording_id] = features


    # Measurements remain in the backend.

    # The frontend receives no automatic plots

    # or acoustic values.


    return {

        "recording_id": recording_id,

        "status": "ready",

        "message": (

            "Audio processed successfully. "

            "Ask SpeechLab a question."

        ),

    }


# ==========================================

# On-demand plots

# ==========================================


# ==========================================
# Voice question ASR proxy (isolated service)
# ==========================================

# The main app contacts a separate local Faster-Whisper microservice, not the public client.
ASR_SERVICE_URL = "http://127.0.0.1:51990/transcribe"
MAX_ASR_BYTES = 10_000_000


# Construct a multipart/form-data HTTP request containing WAV bytes and forward it to ASR.
def forward_asr(audio_data: bytes):
    boundary = "speechlab-" + uuid4().hex
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="question.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8")
    suffix = f"\r\n--{boundary}--\r\n".encode("utf-8")
    request = urllib.request.Request(
        ASR_SERVICE_URL,
        data=prefix + audio_data + suffix,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


# POST /asr: validate a spoken question and proxy it to the isolated ASR service.
@app.post("/asr")
async def transcribe_voice_question(file: UploadFile = File(...)):
    data = await file.read(MAX_ASR_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio recording")
    if len(data) > MAX_ASR_BYTES:
        raise HTTPException(status_code=413, detail="Audio recording exceeds 10 MB")
    # Check the basic RIFF/WAVE header before forwarding; this is not full audio decoding.
    if len(data) < 44 or not data.startswith(b"RIFF") or data[8:12] != b"WAVE":
        raise HTTPException(status_code=400, detail="Expected a WAV recording")

    try:
        result = await run_in_threadpool(forward_asr, data)
    except (urllib.error.URLError, TimeoutError, socket.timeout, ValueError):
        logger.exception("Faster-Whisper ASR request failed")
        raise HTTPException(status_code=503, detail="ASR unavailable. Check service on port 51990")

    return {
        "text": result.get("text", ""),
        "language": result.get("language"),
        "asr_ms": result.get("asr_ms"),
    }


# GET /plots/{recording_id}/{kind}: generate a PNG only when explicitly requested.
@app.get("/plots/{recording_id}/{kind}")

async def recording_plot(

    recording_id: str,

    kind: str,

):

    path = recording_path(recording_id)


    if kind not in {

        "waveform",

        "spectrogram",

        "pitch",

    }:

        raise HTTPException(

            status_code=400,

            detail="Unknown plot type",

        )


    audio, sr = await run_in_threadpool(

        sf.read,

        path,

    )


    try:

        # Run CPU-heavy plotting outside the event loop to keep async requests responsive.
        image_data = await run_in_threadpool(

            make_plot,

            audio,

            sr,

            kind,

        )


    except Exception:

        logger.exception(

            "Plot generation failed"

        )


        raise HTTPException(

            status_code=500,

            detail="Unable to generate plot.",

        )


    return StreamingResponse(

        image_data,

        media_type="image/png",

        headers={

            "Cache-Control": "private, no-store",

        },

    )


# ==========================================

# Chat request schema

# ==========================================


# Pydantic validates the chat payload: recording ID, question, and optional conversation history.
class ChatRequest(BaseModel):

    recording_id: str


    question: str = Field(

        min_length=1,

        max_length=1000,

    )


    history: list[dict[str, str]] = Field(

        default_factory=list,

    )


# ==========================================

# Conversational chat

# ==========================================


# POST /chat: orchestrate acoustic facts, on-demand predictions, LLM explanations, and voice style.
@app.post("/chat")

async def chat(req: ChatRequest):


    path = recording_path(req.recording_id)


    question = req.question.strip()


    if not question:

        raise HTTPException(

            status_code=400,

            detail="Please enter a question.",

        )


    # --------------------------------------

    # 1. Retrieve acoustic measurements

    # --------------------------------------


    # Load or recompute acoustic features for this recording.
    features = await run_in_threadpool(

        get_features,

        req.recording_id,

        path,

    )


    # --------------------------------------

    # 2. Run requested predictions

    # --------------------------------------


    # Predictions are computed only when the question requests them.
    predictions = {}

    prediction_error = None


    if requested_predictions(question):

        try:

            predictions = await run_in_threadpool(

                get_cached_predictions,

                req.recording_id,

                question,

                path,

            )


            logger.info(

                "Prediction results for %s: %s",

                req.recording_id,

                predictions,

            )


        except Exception:

            logger.exception(

                "Prediction pipeline failed"

            )


            prediction_error = (

                "The prediction pipeline failed."

            )


    # --------------------------------------

    # 3. Grounded rule-based response

    # --------------------------------------


    try:

        result = respond(

            question,

            features,

            req.recording_id,

            predictions=predictions,

        )


    except ValueError as exc:

        raise HTTPException(

            status_code=400,

            detail=str(exc),

        )


    # --------------------------------------

    # 4. Prepare Groq context

    # --------------------------------------


    # Start the LLM context with deterministic measurements instead of allowing invented values.
    grounded_context = result["answer"]


    if predictions:

        grounded_context += (

            "\n\nMODEL PREDICTIONS:\n"

            + json.dumps(

                predictions,

                indent=2,

                default=str,

            )

        )


    if prediction_error:

        grounded_context += (

            "\n\nPREDICTION STATUS:\n"

            "A requested model failed. "

            "Do not invent predictions."

        )


        result["prediction_error"] = (

            prediction_error

        )


    # --------------------------------------

    # 5. Protect model predictions

    # --------------------------------------


    # When model predictions exist, prefer the grounded prediction response over a potentially conflicting LLM rewrite.
    successful_predictions = [

        key

        for key in (

            "age",

            "voice_classification",

            "emotion",

        )

        if isinstance(predictions.get(key), dict)

        and (

            predictions[key].get("estimated_age")

            is not None

            or predictions[key].get("class")

            is not None

            or predictions[key].get("predicted_emotion")

            is not None

        )

    ]


    # If the user requested a model prediction,

    # use the grounded response directly.

    # Groq must not replace it with an

    # unsupported or contradictory answer.


    if successful_predictions:

        result["mode"] = "prediction-grounded"


    else:

        # ----------------------------------

        # 6. Ordinary conversational LLM

        # ----------------------------------


        try:

            answer = await explain(

                question,

                features,

                grounded_context,

                req.history[-8:],

            )


            if answer:

                result["answer"] = answer

                result["mode"] = "llm-grounded"


        except Exception:

            logger.exception(

                "SpeechLab LLM request failed"

            )


            result["mode"] = (

                "rule-router-llm-error"

            )


    # --------------------------------------

    # 7. Return response

    # --------------------------------------


    # Prepare text optimized for speech playback, separately from the displayed answer.
    result["spoken_answer"] = spoken_answer(question, result, predictions)

    # Choose a speaking style for optional TTS output.
    result["spoken_emotion"] = voice_style(question)

    return result


# On-demand, locally generated expressive voice. Not invoked if speech is off.

# TTS request schema with length-limited text and speaker/emotion choices.
class TTSRequest(BaseModel):

    text: str = Field(min_length=1, max_length=1500)

    speaker: str = "emily"

    emotion: str = "neutral"


# POST /tts: synthesize speech on demand and return WAV audio bytes.
@app.post("/tts")

async def generate_tts(req: TTSRequest):

    if req.speaker not in {"emily", "paul", "sophie", "steven"}:

        raise HTTPException(status_code=400, detail="Unknown speaker")

    if req.emotion not in {"neutral", "happy", "sad", "angry", "disgusted", "fearful", "surprised"}:

        raise HTTPException(status_code=400, detail="Unknown emotion")

    try:

        # Synthesize audio in a worker thread so model inference does not block the event loop.
        audio = await run_in_threadpool(synthesize_wav, req.text, req.speaker, req.emotion)

    except Exception:

        logger.exception("TTS synthesis failed")

        raise HTTPException(status_code=503, detail="Voice synthesis unavailable. Check model access and installation.")

    return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
