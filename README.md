<div align="center">

<h1>🎙️ SpeechLab AI</h1>
<h3>Your Conversational Speech Scientist</h3>
<p>Listen. Analyze. Visualize. Understand. Speak.</p>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue?style=flat-square)

[Overview](#overview) · [Capabilities](#capabilities) · [Architecture](#architecture) · [Getting started](#getting-started)

<img src="screenshots/speechlab-ai-dashboard.png" alt="SpeechLab AI application dashboard" width="100%" />

</div>

## Overview

**What if a speech laboratory could listen to your voice, analyze its acoustic properties, explain the results and speak back to you?**

SpeechLab AI is an interactive research prototype that brings acoustic phonetics, neural speech processing and conversational AI into a single browser-based environment. Its goal is to make speech analysis more accessible to students, researchers and engineers without replacing established scientific tools.

## Capabilities

| Module | What it does | Technology |
| :--- | :--- | :--- |
| 🎙️ Speech recognition | Transcribe recorded speech | Faster-Whisper |
| 📈 Acoustic analysis | Extract pitch and formant measurements | Librosa, Praat-Parselmouth |
| 📊 Visualization | Explore waveforms, spectrograms and pitch contours | Matplotlib |
| 🧠 Speaker analysis | Estimate age and gender-related model labels | Wav2Vec2, PyTorch |
| 🎭 Emotion recognition | Explore predicted emotion categories | Hugging Face Transformers |
| 💬 Conversational analysis | Explain measurements and tool results | GPT-OSS-20B, Groq |
| 🔊 Speech synthesis | Generate spoken responses | Kokoro TTS |

### Talk to your recording

> What is the average pitch of my voice?
>
> Show me the spectrogram of this recording.
>
> Can you explain my formant measurements?

## Architecture

```mermaid
flowchart TD
    A[Browser dashboard] --> B[FastAPI application]
    B --> C[Acoustic analysis and plots]
    B --> D[Faster-Whisper ASR]
    B --> E[Speaker and emotion models]
    C --> F[Structured acoustic context]
    D --> F
    E --> F
    F --> G[Groq LLM assistant]
    G --> H[Text explanation]
    G --> I[Kokoro TTS]
    H --> A
    I --> A
    C --> A
```

*Conceptual architecture based on the implemented modules.*

### Grounded acoustic intelligence

The LLM receives measured acoustic features, rule-based tool results, visualization context and recent conversation history alongside the user's question. This design aims to connect conversational explanations to actual speech measurements rather than relying solely on the language model's general knowledge.

## Project structure

```text
SpeechLab-AI/
├── speechlab_ai/
│   ├── app/
│   │   ├── acoustics/       # Features and plots
│   │   ├── predictions/     # Speaker and emotion models
│   │   ├── voice/           # Speech output and personality
│   │   ├── chat.py
│   │   ├── llm.py
│   │   └── main.py
│   ├── frontend/
│   ├── .env.example
│   └── requirements.txt
├── speechlab_asr/           # Faster-Whisper service
├── speechlab_kokoro/        # Kokoro synthesis service
├── screenshots/
└── README.md
```

## Getting started

```bash
git clone https://github.com/vidyasagarverma/SpeechLab-AI.git
cd SpeechLab-AI
```

See the [application setup guide](speechlab_ai/README.md) for existing instructions. Configure the LLM using `speechlab_ai/.env.example` as a template for a local `.env` file.

```env
SPEECHLAB_API_KEY=your_groq_api_key
SPEECHLAB_API_BASE=https://api.groq.com/openai/v1
SPEECHLAB_MODEL=openai/gpt-oss-20b
```

The ASR and TTS services require additional dependencies and model configuration. Complete reproducible setup instructions are pending. Never commit your API key or private recordings.

<details>
<summary><b>API reference</b></summary>

| Method | Main application endpoint |
| :--- | :--- |
| GET | `/` |
| POST | `/analyze` |
| POST | `/asr` |
| GET | `/plots/{recording_id}/{kind}` |
| POST | `/chat` |
| POST | `/tts` |

The dedicated ASR service exposes `/transcribe` and `/health`; the Kokoro service exposes `/tts` and `/health`.

</details>

## Research direction

- [ ] Streaming speech analysis and latency optimization
- [ ] Phoneme-level analysis and forced alignment
- [ ] Multilingual and low-resource speech processing
- [ ] Evaluation of acoustic measurements and LLM grounding
- [ ] Reproducible model setup and benchmarking

## Limitations and responsible use

This is a research prototype, not a validated diagnostic or demographic assessment tool. Formant estimates are exploratory; speaker and emotion predictions are uncertain. LLM explanations can be inaccurate, and acoustic measurements and questions may be sent to the configured external provider. Use recordings with consent and do not deploy publicly without appropriate security and retention controls. Accuracy, latency and end-to-end reproducibility have not been formally verified.

---

<div align="center">

**Developed by Vidya Sagar**  
MSc Speech Technology · University of Groningen

[GitHub](https://github.com/vidyasagarverma) · [SpeechBuilder AI](https://github.com/vidyasagarverma/SpeechBuilder-AI)

*Making speech science more accessible through artificial intelligence.*

</div>
