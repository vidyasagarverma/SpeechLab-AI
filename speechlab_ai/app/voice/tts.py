
"""
SpeechLab AI - Kokoro TTS integration.

Keeps the existing synthesize_wav(text, speaker, emotion)
interface used by app/main.py.

Kokoro runs in a separate Python environment and is
accessed through a local HTTP API.
"""

import logging
import os
import time

import requests

logger = logging.getLogger("speechlab.tts")

KOKORO_URL = os.getenv(
    "KOKORO_URL",
    "http://127.0.0.1:51989"
).rstrip("/")

SPEAKERS = {"emily", "paul", "sophie", "steven"}

EMOTIONS = {
    "neutral",
    "happy",
    "sad",
    "angry",
    "disgusted",
    "fearful",
    "surprised",
}


def synthesize_wav(
    text: str,
    speaker: str = "emily",
    emotion: str = "neutral",
) -> bytes:
    """
    Generate speech using the external Kokoro API.

    Returns WAV bytes compatible with the existing
    SpeechLab /tts endpoint.
    """

    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker: {speaker}")

    if emotion not in EMOTIONS:
        raise ValueError(f"Unsupported emotion: {emotion}")

    if not text or not text.strip():
        raise ValueError("Empty text")

    start = time.perf_counter()

    try:
        response = requests.post(
            f"{KOKORO_URL}/tts",
            json={"text": text},
            timeout=(3, 30),
        )

        response.raise_for_status()

        if not response.content.startswith(b"RIFF"):
            raise RuntimeError(
                "Kokoro returned an invalid WAV response"
            )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        logger.info(
            "Kokoro TTS completed in %.2f ms",
            elapsed_ms,
        )

        return response.content

    except requests.RequestException as exc:
        logger.exception("Kokoro API request failed")
        raise RuntimeError(
            "Kokoro TTS service is unavailable"
        ) from exc
