import pyaudio
import threading
import queue
import time
import numpy as np

# --- CONFIGURATION & TUNING ---
# TUNE THIS: Chunk size in seconds.
# TRADE-OFF: 
# Larger (e.g., 5-7s) = Better context, fewer cut-off words, but higher latency.
# Smaller (e.g., 2-3s) = Faster terminal response, but models might hallucinate or miss word boundaries.
RECORD_SECONDS = 4  

FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1024

audio_queue = queue.Queue()

def record_audio():
    """Captures audio from the microphone in chunks and queues it."""
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    print(f"[*] Mic active. Recording in {RECORD_SECONDS}s chunks... (Press Ctrl+C to stop)")
    
    try:
        while True:
            frames = []
            for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                data = stream.read(CHUNK)
                frames.append(data)
            
            # Convert raw bytes to normalized float32 NumPy array for faster-whisper
            audio_data = b''.join(frames)
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_queue.put(audio_np)
            
    except KeyboardInterrupt:
        print("\n[*] Stopping recording...")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()

def transcribe_audio():
    """Consumes audio chunks and transcribes them locally."""
    try:
        from faster_whisper import WhisperModel
        print("[*] Loading Faster-Whisper model (base.en)...")
        # CPU used for maximum compatibility. Swap to 'cuda' if you have an Nvidia GPU.
        model = WhisperModel("base.en", device="cpu", compute_type="int8")
        backend = "faster-whisper"
    except ImportError:
        print("[!] faster-whisper not found. Simulating Ollama fallback path...")
        backend = "ollama"
        # If relying on the starter code's Ollama fallback, it would hook in here.
        
    print("[*] Model loaded. Ready for offline dictation.\n" + "-"*50)
    
    while True:
        audio_np = audio_queue.get()
        if audio_np is None: break
        
        start_time = time.time()
        
        if backend == "faster-whisper":
            segments, _ = model.transcribe(audio_np, beam_size=5, vad_filter=True)
            text = "".join([segment.text for segment in segments]).strip()
        else:
            # Fallback logic block from your starter would go here
            text = "[Ollama fallback transcription output]"
            
        latency = time.time() - start_time
        
        # Only print if speech was actually detected (filters out background noise)
        if text:
            print(f"> {text} \n  [Latency: {latency:.2f}s | Chunk: {RECORD_SECONDS}s]")

if __name__ == "__main__":
    # Run mic recording in a daemon thread so it doesn't block the ML model
    record_thread = threading.Thread(target=record_audio)
    record_thread.daemon = True
    record_thread.start()
    
    try:
        transcribe_audio()
    except KeyboardInterrupt:
        print("[*] Exiting WhisperDesk...")