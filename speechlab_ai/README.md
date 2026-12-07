# SpeechLab AI — Phase 4

## Setup (Windows PowerShell)

```powershell
cd D:\speechlab_ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Record, stop, analyze, and ask questions.

## Optional real LLM (Groq-compatible example)

In the **same PowerShell terminal** before starting uvicorn:

```powershell
$env:SPEECHLAB_API_KEY="YOUR_API_KEY"
$env:SPEECHLAB_API_BASE="https://api.groq.com/openai/v1"
$env:SPEECHLAB_MODEL="llama-3.3-70b-versatile"
python -m uvicorn app.main:app --reload
```

Keep API keys on the backend. Without an API key, the deterministic acoustic question router remains available. If the API fails, the app falls back to the rule router. API costs and rate limits depend on your provider.

## Voice interaction

Click **Ask by voice** to dictate a question using the browser's SpeechRecognition implementation (supported browser required, and recognition may use a cloud service). Tick **Speak answers aloud** to use the browser's built-in speech synthesis. These are prototype voice features, **not** LiveKit, NeMo or Edge TTS. They are not guaranteed to achieve under 500 ms latency.

## Accuracy notes

Formants are exploratory medians over voiced frames; they are not vowel-specific. Spectrograms are calculated from the recorded waveform. Browser recognition availability and latency vary. Audio files are stored in the local `recordings/` directory; delete them when no longer needed. Do not expose this prototype directly to the public internet without authentication, rate limits and file retention controls.
