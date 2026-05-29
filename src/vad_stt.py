import time
import queue
import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
import warnings

# Suppress torchaudio warnings
warnings.filterwarnings("ignore")

class AudioPipeline:
    def __init__(self, sample_rate=16000, silence_threshold=0.7, vad_threshold=0.5):
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.vad_threshold = vad_threshold
        
        print("Loading Silero VAD (Voice Activity Detection)...")
        # Load Silero VAD directly from torch hub
        self.vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True,
            verbose=False
        )
        self.get_speech_timestamps = utils[0]
        
        print("Loading Whisper STT (tiny.en on CPU with INT8 optimization)...")
        # tiny.en is extremely fast and accurate enough for basic routing
        self.stt_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        
        self.audio_queue = queue.Queue()
        self.is_speaking = False
        self.silence_start_time = None
        self.audio_buffer = []

    def audio_callback(self, indata, frames, time_info, status):
        """This is called for each audio block by sounddevice."""
        if status:
            print(status, flush=True)
        # Flatten the audio chunk and add to queue
        self.audio_queue.put(indata.copy().flatten())

    def process_audio(self):
        print("\n=== Audio Pipeline Ready ===")
        print(f"Listening... (Silence threshold to trigger AI: {self.silence_threshold}s)")
        print("Speak into your microphone. Press Ctrl+C to exit.\n")

        # Silero VAD works best with 512 samples per chunk at 16kHz
        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype='float32', callback=self.audio_callback, blocksize=512):
            while True:
                chunk = self.audio_queue.get()
                
                # Convert chunk to tensor for VAD
                audio_tensor = torch.from_numpy(chunk).float()
                
                # Check VAD confidence
                vad_confidence = self.vad_model(audio_tensor, self.sample_rate).item()
                
                if vad_confidence > self.vad_threshold:
                    if not self.is_speaking:
                        print("\n[Speech Detected] ...", end="", flush=True)
                        self.is_speaking = True
                    self.silence_start_time = None
                    self.audio_buffer.append(chunk)
                else:
                    if self.is_speaking:
                        self.audio_buffer.append(chunk)
                        if self.silence_start_time is None:
                            self.silence_start_time = time.time()
                        
                        # Check if silence has lasted longer than our threshold
                        if time.time() - self.silence_start_time > self.silence_threshold:
                            self.is_speaking = False
                            print(" [Silence Detected -> Transcribing]")
                            self.transcribe_buffer()
                            self.audio_buffer = []
                            self.silence_start_time = None

    def transcribe_buffer(self):
        if len(self.audio_buffer) == 0:
            return
            
        start_time = time.time()
        
        # Concatenate all audio chunks
        full_audio = np.concatenate(self.audio_buffer)
        
        # Transcribe using faster-whisper
        # Using beam_size=1 for lowest possible latency (greedy decoding)
        segments, info = self.stt_model.transcribe(full_audio, beam_size=1, language="en")
        
        transcript = "".join([segment.text for segment in segments]).strip()
        end_time = time.time()
        
        latency = end_time - start_time
        
        print(f"\n🗣️  Transcript : '{transcript}'")
        print(f"⏱️  STT Latency: {latency:.3f} seconds (Goal: < 0.5s)\n")
        print("Listening...")

if __name__ == "__main__":
    try:
        pipeline = AudioPipeline()
        pipeline.process_audio()
    except KeyboardInterrupt:
        print("\nExiting...")
