
"""
SpeechLab AI - Automatic Speech Recognition (ASR) Server
========================================================

Description
-----------
This module provides a standalone speech-to-text service
using Faster-Whisper and FastAPI.

It receives an uploaded audio recording, transcribes
the speech into text, detects the spoken language,
and returns the transcription with processing time.

Model
-----
Faster-Whisper Small

Framework
---------
FastAPI:
    Provides HTTP endpoints for the ASR service.

Faster-Whisper:
    Performs speech recognition using an optimized
    implementation of OpenAI's Whisper architecture.

CUDA:
    Runs model inference on an NVIDIA GPU using
    float16 precision.

Processing Pipeline
-------------------
Audio Upload
     |
     v
Save Temporary Audio File
     |
     v
Faster-Whisper Small
     |
     v
Speech Transcription
     |
     v
Automatic Language Detection
     |
     v
Calculate Processing Time
     |
     v
Return JSON Response
     |
     v
Delete Temporary File

API Endpoints
-------------
GET /health
    Returns the ASR server status.

POST /transcribe
    Accepts an uploaded audio file and returns
    recognized text, language, and processing time.

Project: SpeechLab AI
Module: Automatic Speech Recognition
"""


# ============================================================
# 1. IMPORT STANDARD PYTHON LIBRARIES
# ============================================================

# Provides access to operating-system functions,
# environment variables, and filesystem operations.
import os

# Provides temporary files for uploaded recordings.
import tempfile

# Provides high-resolution timing functions.
import time


# ============================================================
# 2. CONFIGURE CUDA DLL PATHS
# ============================================================

# Directory containing PyTorch's Windows DLL files.
#
# These libraries may be needed by GPU-related
# dependencies in the ASR environment.
#
# The directory is configured before importing
# Faster-Whisper.

torch_lib = (
    r"D:\speechlab_asr_venv\Lib\site-packages\torch\lib"
)

# Check whether the PyTorch DLL directory exists.

if os.path.isdir(torch_lib):

    # Register the directory for Windows DLL loading.
    #
    # This is supported on Windows and helps Python
    # locate native libraries during module loading.

    os.add_dll_directory(torch_lib)

    # Also prepend the directory to the PATH variable.
    #
    # This allows processes and dependencies that use
    # PATH-based lookup to locate the DLL files.

    os.environ["PATH"] = (
        torch_lib
        + os.pathsep
        + os.environ.get("PATH", "")
    )


# ============================================================
# 3. IMPORT FASTAPI AND FASTER-WHISPER
# ============================================================

# FastAPI:
#     Creates the HTTP application.
#
# UploadFile:
#     Represents an uploaded audio file.
#
# File:
#     Declares a file-upload request parameter.

from fastapi import FastAPI, UploadFile, File

# WhisperModel:
#     Loads and runs the Faster-Whisper ASR model.

from faster_whisper import WhisperModel


# ============================================================
# 4. INITIALIZE FASTAPI APPLICATION
# ============================================================

# Create the FastAPI application.
#
# The title appears in the automatically generated
# API documentation at /docs.

app = FastAPI(
    title="SpeechLab ASR"
)


# ============================================================
# 5. LOAD THE FASTER-WHISPER MODEL
# ============================================================

# Print a startup message to the terminal.
#
# This helps identify when model loading begins.

print(
    "Loading Faster-Whisper Small on GPU..."
)

# Initialize the speech recognition model.
#
# "small":
#     Uses the Whisper Small model.
#
# device="cuda":
#     Runs inference on an NVIDIA GPU.
#
# compute_type="float16":
#     Uses 16-bit floating-point computation.
#     This can reduce GPU memory usage and
#     improve inference performance.
#
# download_root:
#     Specifies where model files are downloaded
#     or loaded from.
#
# The model is initialized when the server starts,
# rather than on every transcription request.

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="float16",
    download_root=r"D:\speechlab_asr\models"
)


# ============================================================
# 6. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():
    """
    Return the ASR server's basic status information.

    Endpoint
    --------
    GET /health

    Returns
    -------
    dict
        status:
            Server status.

        model:
            Name of the loaded ASR model.

        device:
            Configured inference device.

    Example Response
    ----------------
    {
        "status": "ok",
        "model": "faster-whisper-small",
        "device": "cuda"
    }
    """

    # Return basic service information.
    #
    # This endpoint can be used by the main SpeechLab AI
    # backend to check whether the ASR server is running.

    return {
        "status": "ok",
        "model": "faster-whisper-small",
        "device": "cuda"
    }


# ============================================================
# 7. SPEECH TRANSCRIPTION ENDPOINT
# ============================================================

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    """
    Transcribe an uploaded audio recording.

    Endpoint
    --------
    POST /transcribe

    Parameters
    ----------
    file : UploadFile
        Audio file uploaded through a multipart
        form-data request.

    Returns
    -------
    dict
        text:
            Recognized speech transcription.

        language:
            Language code detected by Whisper.

        asr_ms:
            Transcription processing time
            in milliseconds.

    Notes
    -----
    The uploaded recording is saved temporarily
    because Faster-Whisper is given a file path.

    The temporary file is deleted after processing,
    including when transcription raises an exception.
    """

    # --------------------------------------------------------
    # STEP 1: DETERMINE FILE EXTENSION
    # --------------------------------------------------------

    # Extract the extension from the uploaded filename.
    #
    # Example:
    # "recording.wav" -> ".wav"
    #
    # If no extension exists, use ".wav" as the default.
    #
    # The extension is used for the temporary filename.

    suffix = (
        os.path.splitext(file.filename or "")[1]
        or ".wav"
    )

    # Initialize the temporary file path.
    #
    # This allows the finally block to check
    # whether a temporary file was created.

    path = None

    # --------------------------------------------------------
    # STEP 2: PROCESS AUDIO WITH ERROR-SAFE CLEANUP
    # --------------------------------------------------------

    try:

        # ----------------------------------------------------
        # STEP 3: CREATE TEMPORARY AUDIO FILE
        # ----------------------------------------------------

        # Create a temporary file on disk.
        #
        # delete=False:
        #     Keeps the file available after closing it.
        #
        # This is useful on Windows because other
        # libraries may need to reopen the file.
        #
        # suffix=suffix:
        #     Preserves the uploaded file extension.

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            # Store the temporary file path.

            path = temp.name

            # Read the uploaded audio data asynchronously.
            #
            # Write the audio bytes to the temporary file.

            temp.write(
                await file.read()
            )

        # ----------------------------------------------------
        # STEP 4: START PERFORMANCE TIMER
        # ----------------------------------------------------

        # Record the current high-resolution time.
        #
        # perf_counter() is suitable for measuring
        # elapsed processing time.

        start = time.perf_counter()

        # ----------------------------------------------------
        # STEP 5: RUN SPEECH RECOGNITION
        # ----------------------------------------------------

        # Pass the temporary audio file to Faster-Whisper.
        #
        # beam_size=1:
        #     Uses a beam size of one for faster decoding.
        #
        # vad_filter=False:
        #     Disables Faster-Whisper's built-in
        #     voice activity detection filter.
        #
        # language=None:
        #     Allows Whisper to detect the spoken language.
        #
        # segments:
        #     Iterable containing recognized speech segments.
        #
        # info:
        #     Metadata including the detected language.

        segments, info = model.transcribe(
            path,
            beam_size=1,
            vad_filter=False,
            language=None
        )

        # ----------------------------------------------------
        # STEP 6: COMBINE TRANSCRIPTION SEGMENTS
        # ----------------------------------------------------

        # Faster-Whisper returns speech in segments.
        #
        # Iterate through the segments and extract
        # the recognized text.
        #
        # strip():
        #     Removes surrounding whitespace.
        #
        # " ".join():
        #     Combines the segments into one string.
        #
        # Iterating through segments also triggers
        # the transcription work, because Faster-Whisper
        # returns a generator of segments.

        text = " ".join(
            segment.text.strip()
            for segment in segments
        )

        # ----------------------------------------------------
        # STEP 7: CALCULATE ASR PROCESSING TIME
        # ----------------------------------------------------

        # Measure elapsed time from the start of
        # transcription to completion.
        #
        # Multiply by 1000 to convert seconds
        # into milliseconds.
        #
        # This measures transcription processing time,
        # not the entire HTTP request duration.

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        # ----------------------------------------------------
        # STEP 8: RETURN TRANSCRIPTION RESULT
        # ----------------------------------------------------

        # Return the recognized text, detected
        # language, and processing time as JSON.

        return {
            "text": text,

            "language": info.language,

            "asr_ms": round(
                elapsed_ms,
                2
            )
        }

    # ========================================================
    # 8. CLEAN UP TEMPORARY FILE
    # ========================================================

    finally:

        # The finally block runs whether the
        # transcription succeeds or fails.
        #
        # Check that a temporary path was assigned
        # and the file still exists.

        if path and os.path.exists(path):

            # Delete the temporary recording
            # from the server's filesystem.

            os.remove(path)
