<div align="center">



\# 🎙️ SpeechLab AI



\### Your Conversational Speech Scientist



\*\*Bridging Acoustic Phonetics, Neural Speech Technology and Conversational AI\*\*



!\[Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge\&logo=python\&logoColor=white)

!\[PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge\&logo=pytorch\&logoColor=white)

!\[FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge\&logo=fastapi\&logoColor=white)

!\[Hugging Face](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge\&logo=huggingface\&logoColor=black)



!\[Whisper](https://img.shields.io/badge/ASR-Faster--Whisper-blue)

!\[Kokoro](https://img.shields.io/badge/TTS-Kokoro-purple)

!\[LLM](https://img.shields.io/badge/LLM-GPT--OSS--20B-orange)

!\[Status](https://img.shields.io/badge/Status-Research\_Prototype-green)



\*\*Acoustic Analysis · Speech Recognition · Speech Synthesis · Conversational Intelligence\*\*



\[Overview](#overview) •

\[Architecture](#system-architecture) •

\[Features](#key-features) •

\[Research](#research-applications) •

\[Roadmap](#development-roadmap)



</div>



\---



\## Overview



SpeechLab AI is a research-oriented conversational speech laboratory that integrates traditional speech signal processing, modern neural speech models and large language models into a unified interactive platform.



The platform enables users to record or upload speech, explore acoustic characteristics, visualize speech signals and interact with their recordings through natural language.



Rather than requiring users to navigate multiple specialized speech analysis tools, SpeechLab AI explores a conversational approach to understanding speech.



> What if a speech analysis laboratory could listen, analyze, visualize, explain and speak back to you?



\---



\## Application Interface



<div align="center">



<img src="screenshots/speechlab-ai-dashboard.png" width="90%" alt="SpeechLab AI Dashboard">



\*SpeechLab AI prototype demonstrating conversational speech exploration and spectrogram visualization.\*



</div>



The interface brings together audio recording, acoustic analysis, conversational interaction and speech visualization within a single environment.



\---



\## Research Motivation



Understanding human speech involves analyzing multiple layers of information:



\- Acoustic characteristics

\- Fundamental frequency and prosody

\- Spectral and formant information

\- Linguistic content

\- Speaker characteristics

\- Emotional expression



Traditional tools such as Praat and Python-based signal processing libraries provide powerful analytical capabilities. However, interpreting their outputs often requires specialized knowledge.



SpeechLab AI investigates how conversational AI can make these analytical capabilities more accessible to students, researchers and speech technology practitioners.



The long-term vision is to develop an intelligent speech research assistant capable of connecting numerical acoustic measurements with meaningful explanations.



\---



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[Audio Recording or Upload] --> B\[SpeechLab AI Dashboard]

&#x20;   B --> C\[FastAPI Backend]



&#x20;   C --> D\[Acoustic Analysis]

&#x20;   C --> E\[Faster-Whisper ASR]

&#x20;   C --> F\[Speaker Attribute Estimation]

&#x20;   C --> G\[Emotion Recognition]



&#x20;   D --> H\[Acoustic Measurements]

&#x20;   D --> I\[Speech Visualization]



&#x20;   H --> J\[Grounded Context]

&#x20;   E --> J

&#x20;   F --> J

&#x20;   G --> J



&#x20;   J --> K\[Conversational LLM]

&#x20;   K --> L\[Text Explanation]

&#x20;   K --> M\[Kokoro TTS]



&#x20;   L --> B

&#x20;   M --> B

&#x20;   I --> B



&#x20;   style A fill:#2563eb,color:#fff

&#x20;   style C fill:#0d9488,color:#fff

&#x20;   style J fill:#7c3aed,color:#fff

&#x20;   style K fill:#ea580c,color:#fff

&#x20;   style M fill:#2563eb,color:#fff

```



Conceptual architecture of the modular speech processing and conversational interaction workflow.



\---



\## Key Features



\### 01. Acoustic Speech Analysis



Traditional digital signal processing and acoustic phonetics using Librosa and Praat-Parselmouth.



\- Fundamental frequency analysis

\- Formant estimation

\- Acoustic feature extraction

\- Speech waveform analysis

\- Recording-level acoustic measurements



\### 02. Interactive Speech Visualization



Visual representations of speech signals help users explore their acoustic properties.



| Visualization | Purpose |

|---|---|

| Waveform | Time-domain speech representation |

| Spectrogram | Time-frequency analysis |

| Pitch contour | Fundamental frequency variation |

| Formant measurements | Vocal tract resonance analysis |



\### 03. Automatic Speech Recognition



A dedicated Faster-Whisper inference service converts recorded speech into text.



\- Neural speech recognition

\- Audio transcription

\- Independent inference service

\- FastAPI-based communication



\### 04. Speaker Attribute Estimation



A Wav2Vec2-based prediction module explores speaker characteristics from speech recordings.



\- Age estimation

\- Gender-related model predictions

\- Pretrained speech representations

\- PyTorch-based inference



These predictions are exploratory model estimates, not verified demographic information.



\### 05. Speech Emotion Recognition



A dedicated emotion classification module based on Hugging Face Transformers.



The module explores emotional characteristics represented in speech signals.



Predicted emotion categories should not be interpreted as definitive evidence of a speaker's emotional state.



\### 06. Neural Speech Synthesis



A dedicated Kokoro TTS service enables spoken interaction with the speech laboratory.



\- Neural text-to-speech generation

\- Independent synthesis service

\- Audio response generation

\- Voice-based conversational interaction



\### 07. Conversational Speech Intelligence



Users can interact with speech recordings through natural language questions.



Example questions:



\- What is the average pitch of my recording?

\- Can you explain the spectrogram?

\- Show me the waveform.

\- What are the estimated formant frequencies?

\- Can you transcribe this recording?

\- What emotion does the model predict?



\---



\## Grounded Acoustic Intelligence



A central design principle of SpeechLab AI is to connect language model responses with actual speech measurements.



Instead of relying exclusively on an LLM's general knowledge, the application constructs a structured context containing:



| Context | Description |

|---|---|

| Acoustic measurements | Features extracted from recorded speech |

| Tool results | Outputs from speech analysis modules |

| Visualization context | Information about requested acoustic plots |

| Conversation history | Recent conversational interactions |

| User question | Current speech analysis request |



```mermaid

flowchart LR

&#x20;   A\[Speech Signal] --> B\[Acoustic Features]

&#x20;   B --> C\[Structured Context]

&#x20;   D\[Tool Results] --> C

&#x20;   E\[User Question] --> C

&#x20;   F\[Conversation History] --> C

&#x20;   C --> G\[GPT-OSS-20B]

&#x20;   G --> H\[Grounded Explanation]

```



This architecture aims to reduce unsupported responses and improve the interpretability of speech analysis results.



Grounding reduces the opportunity for unsupported claims but does not eliminate LLM errors.



\---



\## Technology Stack



| Domain | Technology |

|---|---|

| Programming | Python |

| Deep Learning | PyTorch |

| Speech Recognition | Faster-Whisper |

| Speech Synthesis | Kokoro TTS |

| Speech Representations | Wav2Vec2 |

| Emotion Recognition | Hugging Face Transformers |

| Acoustic Analysis | Librosa, Praat-Parselmouth |

| Scientific Computing | NumPy, SciPy |

| Audio Processing | SoundFile |

| Visualization | Matplotlib |

| Large Language Model | GPT-OSS-20B |

| LLM Inference Provider | Groq |

| Backend | FastAPI |

| Frontend | HTML, JavaScript |

| API Communication | HTTPX, REST API |



\---



\## Repository Structure



```text

SpeechLab-AI/

│

├── speechlab\_ai/

│   ├── app/

│   │   ├── acoustics/

│   │   │   ├── features.py

│   │   │   └── plots.py

│   │   │

│   │   ├── predictions/

│   │   │   ├── age\_gender.py

│   │   │   ├── emotion.py

│   │   │   └── router.py

│   │   │

│   │   ├── voice/

│   │   │   ├── personality.py

│   │   │   └── tts.py

│   │   │

│   │   ├── chat.py

│   │   ├── llm.py

│   │   └── main.py

│   │

│   ├── frontend/

│   ├── .env.example

│   └── requirements.txt

│

├── speechlab\_asr/

│   └── asr\_server.py

│

├── speechlab\_kokoro/

│   └── kokoro\_server.py

│

├── screenshots/

├── .gitignore

└── README.md

```



Private recordings, API credentials, virtual environments and model weights are excluded from version control.



\---



\## API Reference



\### Main Application



| Method | Endpoint | Purpose |

|---|---|---|

| GET | `/` | Application dashboard |

| POST | `/analyze` | Acoustic feature extraction |

| POST | `/asr` | Speech recognition |

| GET | `/plots/{recording\_id}/{kind}` | Acoustic visualization |

| POST | `/chat` | Conversational speech analysis |

| POST | `/tts` | Speech synthesis |



\### Independent Inference Services



| Service | Endpoint | Purpose |

|---|---|---|

| Faster-Whisper | `/transcribe` | Audio transcription |

| Faster-Whisper | `/health` | Service health check |

| Kokoro TTS | `/tts` | Speech generation |

| Kokoro TTS | `/health` | Service health check |



\---



\## Getting Started



Clone the repository:



```bash

git clone https://github.com/vidyasagarverma/SpeechLab-AI.git

cd SpeechLab-AI

```



The application consists of three independent components:



1\. Main speech analysis application.

2\. Faster-Whisper recognition service.

3\. Kokoro speech synthesis service.



Refer to the existing \[application documentation](speechlab\_ai/README.md) for the main application setup.



Configure the LLM integration using the provided `.env.example` template.



```env

SPEECHLAB\_API\_KEY=your\_groq\_api\_key

SPEECHLAB\_API\_BASE=https://api.groq.com/openai/v1

SPEECHLAB\_MODEL=openai/gpt-oss-20b

```



Additional neural model dependencies, checkpoints and service configuration are required. Complete reproducible installation instructions are under development.



\---



\## Research Applications



SpeechLab AI is intended to support exploration in:



\- Acoustic phonetics

\- Speech signal processing

\- Explainable speech AI

\- Conversational speech interfaces

\- Speech technology education

\- Human-computer interaction

\- Speech emotion recognition

\- Multimodal speech intelligence

\- LLM-assisted scientific interpretation



\---



\## Development Roadmap



\### Prototype Components



\- \[x] Browser-based speech recording interface

\- \[x] Audio upload and playback

\- \[x] Acoustic feature extraction

\- \[x] Spectrogram visualization

\- \[x] Conversational speech analysis

\- \[x] Grounded LLM integration

\- \[x] Faster-Whisper service implementation

\- \[x] Kokoro TTS service implementation

\- \[x] Speaker attribute prediction module

\- \[x] Emotion recognition module



\### Future Research and Engineering



\- \[ ] Real-time streaming speech analysis

\- \[ ] Multilingual acoustic analysis

\- \[ ] Low-resource language integration

\- \[ ] Interactive phoneme-level analysis

\- \[ ] Forced alignment

\- \[ ] Advanced prosody analysis

\- \[ ] Emotion intensity estimation

\- \[ ] Acoustic feature comparison across recordings

\- \[ ] Model benchmarking and evaluation

\- \[ ] LLM response grounding evaluation

\- \[ ] Latency optimization

\- \[ ] Containerized deployment

\- \[ ] Reproducible model setup



\---



\## Responsible Speech AI



Speech recordings may contain sensitive personal and biometric information.



SpeechLab AI is designed as a research and educational prototype.



\- Recordings should be collected with informed consent.

\- Speaker attributes and emotions should be treated as uncertain model predictions.

\- Formant estimates are exploratory and not necessarily vowel-specific.

\- LLM explanations may contain inaccuracies.

\- Acoustic measurements and user questions may be transmitted to the configured external LLM provider.

\- Private recordings and credentials must not be published.

\- The application should not be exposed publicly without appropriate authentication and data protection controls.



\---



\## Current Status



SpeechLab AI is an independent speech technology research and engineering prototype.



The project explores the integration of traditional speech science, pretrained neural speech models and conversational AI.



End-to-end reproducibility, prediction accuracy and inference latency have not yet been formally benchmarked.



\---



\## Author



\*\*Vidya Sagar\*\*



MSc Speech Technology — University of Groningen



Background in Statistics, NLP, Speech Engineering and Artificial Intelligence.



\*\*Research Interests\*\*



Multilingual ASR · Neural TTS · Low-Resource Languages · Acoustic Analysis · Conversational AI · Educational AI



\[GitHub](https://github.com/vidyasagarverma) |

\[Portfolio](https://sagar94.pythonanywhere.com) |

\[SpeechBuilder AI](https://github.com/vidyasagarverma/SpeechBuilder-AI)



\---



<div align="center">



\### Making Speech Science More Accessible Through Artificial Intelligence



🎙️ Listen · Analyze · Visualize · Understand · Speak



</div>

