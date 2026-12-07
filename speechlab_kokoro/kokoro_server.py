
"""
SpeechLab AI - Kokoro Text-to-Speech (TTS) Server
=================================================

Description
-----------
This module provides a Text-to-Speech API for SpeechLab AI using
the pretrained Kokoro-82M model.

The server receives text through a FastAPI endpoint, generates
speech using Kokoro, and returns the result as a WAV audio file.

Main Features
-------------
1. Automatic GPU (CUDA) or CPU selection.
2. Model initialization once during server startup.
3. Text validation using Pydantic.
4. Thread-safe inference using a lock.
5. Audio generation using Kokoro-82M.
6. Conversion of generated audio into WAV format.
7. Measurement of TTS processing time.
8. Health-check endpoint.

Model
-----
Repository: hexgrad/Kokoro-82M
Voice: af_heart
Language: American English
Sampling rate: 24000 Hz

API Endpoints
-------------
GET  /health : Check server status.
POST /tts    : Convert input text into WAV audio.

Run Command
-----------
cd D:\\speechlab_kokoro

D:\\speechlab_kokoro_venv\\Scripts\\python.exe -m uvicorn \
    kokoro_server:app --host 127.0.0.1 --port 51989

API Documentation
-----------------
http://127.0.0.1:51989/docs

Project: SpeechLab AI
Component: Text-to-Speech
"""

# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Provides an in-memory binary buffer for WAV generation.
import io

# Used to measure the time required for speech synthesis.
import time

# Provides a lock to prevent concurrent model inference.
import threading

# NumPy handles audio arrays and combines generated chunks.
import numpy as np

# SoundFile encodes NumPy audio arrays into WAV format.
import soundfile as sf

# PyTorch provides GPU detection, tensors, and inference mode.
import torch

# FastAPI creates HTTP endpoints and handles API errors.
from fastapi import FastAPI, HTTPException

# Response allows us to return WAV audio directly.
from fastapi.responses import Response

# Pydantic validates the input received by the API.
from pydantic import BaseModel, Field

# KPipeline provides the pretrained Kokoro TTS pipeline.
from kokoro import KPipeline


# ============================================================
# 2. INITIALIZE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="SpeechLab Kokoro TTS"
)

# The FastAPI application receives requests from SpeechLab AI
# and sends back synthesized speech.


# ============================================================
# 3. DEFINE TTS CONFIGURATION
# ============================================================

# Output audio sampling rate in samples per second.
SAMPLE_RATE = 24000

# Kokoro voice preset used for speech generation.
VOICE = "af_heart"

# Detect whether a CUDA-compatible GPU is available.
#
# If CUDA is available, use the GPU for model inference.
# Otherwise, run the model on the CPU.
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading Kokoro on {device}...")


# ============================================================
# 4. LOAD THE KOKORO MODEL
# ============================================================

# Initialize the pretrained Kokoro-82M model.
#
# lang_code="a":
#     Selects the American English language pipeline.
#
# repo_id:
#     Hugging Face repository containing the model.
#
# device:
#     Specifies whether inference runs on CUDA or CPU.
#
# The model is loaded once when this module starts.
# It is reused for subsequent requests, avoiding repeated
# model initialization.

pipeline = KPipeline(
    lang_code="a",
    repo_id="hexgrad/Kokoro-82M",
    device=device,
)


# ============================================================
# 5. CREATE AN INFERENCE LOCK
# ============================================================

# The lock ensures that only one request at a time performs
# speech synthesis within this Python process.
#
# This helps prevent simultaneous requests from competing
# for GPU resources.
#
# Other requests wait until the lock becomes available.
#
# Note:
# The lock does not coordinate separate Uvicorn worker
# processes.

inference_lock = threading.Lock()

print("Kokoro ready.")


# ============================================================
# 6. DEFINE INPUT REQUEST FORMAT
# ============================================================

class TTSRequest(BaseModel):
    """
    Validate incoming text-to-speech requests.

    Attributes
    ----------
    text : str
        Text to convert into speech.

        Minimum length: 1 character.
        Maximum length: 1000 characters.

    Example
    -------
    {
        "text": "Hello, welcome to SpeechLab AI."
    }

    FastAPI automatically validates incoming JSON using
    this Pydantic model.
    """

    text: str = Field(
        min_length=1,
        max_length=1000
    )


# ============================================================
# 7. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():
    """
    Return basic information about the TTS service.

    Endpoint
    --------
    GET /health

    Returns
    -------
    dict
        status:
            Indicates that application initialization
            has completed.

        model:
            Name of the configured TTS model.

        device:
            Device selected for inference.

        sample_rate:
            Sampling rate of generated audio.

    Example Response
    ----------------
    {
        "status": "ready",
        "model": "Kokoro-82M",
        "device": "cuda",
        "sample_rate": 24000
    }

    Note
    ----
    This endpoint reports server configuration.
    It does not perform a test speech synthesis.
    """

    return {
        "status": "ready",
        "model": "Kokoro-82M",
        "device": device,
        "sample_rate": SAMPLE_RATE,
    }


# ============================================================
# 8. TEXT-TO-SPEECH ENDPOINT
# ============================================================

@app.post("/tts")
def synthesize(request: TTSRequest):
    """
    Convert input text into synthesized WAV audio.

    Endpoint
    --------
    POST /tts

    Parameters
    ----------
    request : TTSRequest
        Validated JSON request containing the text
        to synthesize.

    Processing Steps
    ----------------
    1. Start the performance timer.
    2. Acquire the inference lock.
    3. Generate speech using Kokoro.
    4. Convert PyTorch tensors into NumPy arrays.
    5. Collect the generated audio chunks.
    6. Concatenate chunks into one waveform.
    7. Encode the waveform into WAV format.
    8. Calculate elapsed processing time.
    9. Return WAV audio and timing headers.

    Returns
    -------
    Response
        WAV audio with media type "audio/wav".

    Response Headers
    ----------------
    X-TTS-Time-Ms:
        Server-side processing time in milliseconds.

    X-Audio-Duration-S:
        Duration of the generated audio in seconds.

    Raises
    ------
    HTTPException
        HTTP 500 if synthesis or audio processing fails.

    Notes
    -----
    This endpoint returns the complete generated audio.
    It does not stream audio chunks to the client.
    """

    # --------------------------------------------------------
    # STEP 1: START PERFORMANCE TIMER
    # --------------------------------------------------------

    # perf_counter() provides a high-resolution timer.
    # It is used to measure elapsed request processing time.

    start = time.perf_counter()

    # Store audio chunks generated by the Kokoro pipeline.
    chunks = []

    try:

        # ----------------------------------------------------
        # STEP 2: RUN MODEL INFERENCE
        # ----------------------------------------------------

        # inference_lock:
        #     Allows one synthesis operation at a time.
        #
        # torch.inference_mode():
        #     Disables gradient tracking during inference,
        #     reducing unnecessary memory usage.

        with inference_lock, torch.inference_mode():

            # Pass the input text to Kokoro.
            #
            # voice:
            #     Selects the configured voice preset.
            #
            # speed=1:
            #     Uses the normal speech generation speed.

            for result in pipeline(
                request.text,
                voice=VOICE,
                speed=1,
            ):

                # ------------------------------------------------
                # STEP 3: EXTRACT GENERATED AUDIO
                # ------------------------------------------------

                # Kokoro may return multiple generated chunks.
                # Process only results containing audio.

                if result.audio is not None:

                    audio = result.audio

                    # Convert PyTorch tensors into NumPy arrays.
                    #
                    # detach():
                    #     Removes the tensor from autograd tracking.
                    #
                    # cpu():
                    #     Moves the tensor into CPU memory.
                    #
                    # numpy():
                    #     Converts the tensor into a NumPy array.

                    if isinstance(audio, torch.Tensor):
                        audio = audio.detach().cpu().numpy()

                    # Convert the chunk into a one-dimensional
                    # array and add it to the list.

                    chunks.append(
                        np.asarray(audio).reshape(-1)
                    )

        # ----------------------------------------------------
        # STEP 4: CHECK WHETHER AUDIO WAS GENERATED
        # ----------------------------------------------------

        # If Kokoro produced no usable audio chunks,
        # stop processing and raise an error.

        if not chunks:
            raise RuntimeError("No audio generated")

        # ----------------------------------------------------
        # STEP 5: COMBINE AUDIO CHUNKS
        # ----------------------------------------------------

        # Concatenate the generated chunks into one waveform.
        #
        # astype(np.float32):
        #     Converts the waveform into 32-bit floating-point
        #     values for audio processing.

        waveform = np.concatenate(
            chunks
        ).astype(np.float32)

        # ----------------------------------------------------
        # STEP 6: CONVERT WAVEFORM TO WAV
        # ----------------------------------------------------

        # Create an in-memory binary buffer.
        #
        # This avoids writing a temporary WAV file to disk.

        buffer = io.BytesIO()

        # Encode the generated waveform as WAV audio.
        #
        # Parameters:
        # buffer:
        #     Destination for the WAV data.
        #
        # waveform:
        #     Generated speech samples.
        #
        # SAMPLE_RATE:
        #     Output sampling rate (24000 Hz).
        #
        # format="WAV":
        #     Specifies the output audio format.

        sf.write(
            buffer,
            waveform,
            SAMPLE_RATE,
            format="WAV"
        )

        # ----------------------------------------------------
        # STEP 7: CALCULATE PROCESSING TIME
        # ----------------------------------------------------

        # Calculate elapsed time since the request began.
        #
        # This includes synthesis, chunk combination,
        # WAV encoding, and any wait for the inference lock.
        #
        # It does not include network delivery time.

        elapsed = time.perf_counter() - start

        # ----------------------------------------------------
        # STEP 8: RETURN AUDIO RESPONSE
        # ----------------------------------------------------

        # Return the complete WAV file as binary data.
        #
        # X-TTS-Time-Ms:
        #     Processing time converted to milliseconds.
        #
        # X-Audio-Duration-S:
        #     Number of audio samples divided by sample rate.
        #
        # Example:
        # 48000 samples / 24000 Hz = 2 seconds.

        return Response(
            content=buffer.getvalue(),
            media_type="audio/wav",
            headers={
                "X-TTS-Time-Ms": f"{elapsed * 1000:.2f}",
                "X-Audio-Duration-S": (
                    f"{len(waveform) / SAMPLE_RATE:.2f}"
                ),
            },
        )

    # --------------------------------------------------------
    # STEP 9: HANDLE ERRORS
    # --------------------------------------------------------

    except Exception as exc:

        # If an error occurs during speech synthesis or
        # audio processing, return an HTTP 500 response.
        #
        # For production use, detailed internal errors
        # should be logged rather than exposed to clients.

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )
