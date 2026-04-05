# WhisperDesk 🎙️

A fully offline, real-time speech-to-text dictation tool built in Python. WhisperDesk captures audio from your microphone and transcribes it directly to the terminal using local ML models (zero cloud dependencies). 

**Build Time:** ~60-90 minutes  
**Tech Stack:** `faster-whisper` (Primary), `ollama` (Fallback), `pyaudio`, `threading`, `numpy`.

## ⚙️ Setup Instructions

1. **Install PortAudio** (Required for PyAudio):
   - Mac: `brew install portaudio`
   - Linux: `sudo apt-get install portaudio19-dev`
   - Windows: Handled automatically via pip in most cases.
2. **Install Python dependencies**:
   ```bash
   pip install pyaudio faster-whisper numpy