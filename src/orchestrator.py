import time
import queue
import numpy as np
import sounddevice as sd
import torch
import warnings
import os
import re
import json
from faster_whisper import WhisperModel
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
from piper import PiperVoice
from db_manager import MockDB

warnings.filterwarnings("ignore")

class MedNexaOrchestrator:
    def __init__(self):
        self.sample_rate = 16000
        
        print("\n--- Initializing MedNexa Orchestrator ---")
        
        # 1. Init Piper TTS
        print("Loading Piper TTS (en_US-lessac-medium)...")
        # Piper requires the .onnx model and the .json config
        tts_model_path = hf_hub_download(repo_id="rhasspy/piper-voices", filename="en/en_US/lessac/medium/en_US-lessac-medium.onnx")
        tts_config_path = hf_hub_download(repo_id="rhasspy/piper-voices", filename="en/en_US/lessac/medium/en_US-lessac-medium.onnx.json")
        self.tts_voice = PiperVoice.load(tts_model_path, config_path=tts_config_path)
        
        # 2. Init LLM
        print("Loading Llama-3.2-1B (Q4_K_M)...")
        llm_model_path = hf_hub_download(repo_id="bartowski/Llama-3.2-1B-Instruct-GGUF", filename="Llama-3.2-1B-Instruct-Q4_K_M.gguf")
        self.llm = Llama(
            model_path=llm_model_path,
            n_ctx=2048,
            n_threads=os.cpu_count(),
            verbose=False
        )
        # Load hospital configuration
        config_path = os.path.join(os.path.dirname(__file__), 'hospital_config.json')
        self.hospital_info_str = "No specific hospital configuration provided."
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                
            self.hospital_info_str = f"Hospital Name: {config.get('hospital_name', 'MedNexa')}\n"
            self.hospital_info_str += f"Address: {config.get('address', '')}\n"
            self.hospital_info_str += f"Contact: {config.get('contact_number', '')}\n"
            self.hospital_info_str += f"Hours: {config.get('working_hours', '')}\n"
            
            self.hospital_info_str += "Departments and Doctors:\n"
            for dept in config.get('departments', []):
                self.hospital_info_str += f"- {dept['name']}:\n"
                for doc in dept.get('doctors', []):
                    self.hospital_info_str += f"  * {doc['name']} ({doc['specialty']}). Available: {doc['available_days']}, {doc['available_times']}.\n"
        
        self.db = MockDB(os.path.join(os.path.dirname(__file__), 'mock_db.json'))
        
        self.chat_history = [
            {"role": "system", "content": ""}
        ]
        
        # 3. Init STT and VAD
        print("Loading Whisper STT...")
        self.stt_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        
        print("Loading Silero VAD...")
        self.vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True,
            verbose=False
        )
        
        self.audio_queue = queue.Queue()
        self.audio_buffer = []
        self.is_speaking = False
        self.silence_start_time = None
        self.listening = False
        self.interrupted = False
        self.interruption_frames = 0

    def update_system_prompt(self):
        bookings = self.db.get_all_bookings()
        bookings_str = "None"
        if bookings:
            bookings_str = ", ".join([f"{b['doctor']} at {b['time']}" for b in bookings])
            
        system_content = f"You are a professional, polite hospital AI receptionist for MedNexa. Your job is to assist patients with booking appointments, checking doctor availability, and answering basic clinic queries.\n\nHOSPITAL INFORMATION:\n{self.hospital_info_str}\n\nCURRENTLY BOOKED SLOTS (NOT AVAILABLE):\n{bookings_str}\n\nCRITICAL RULES:\n1. Keep responses extremely concise (1-2 sentences max).\n2. NEVER use markdown, emojis, asterisks, or special formatting because your text is read by a TTS engine. The ONLY exception is the bracketed action tag.\n3. Do not provide medical advice or instructions on self-harm or medical procedures. If asked, politely decline and redirect them to a professional.\n4. Be empathetic but professional and direct.\n5. Answer only questions related to hospital, doctors, appointments, or general reception tasks.\n6. AUTOMATIC BOOKING/CANCEL: If the patient wants to book, suggest available times based on the doctor's schedule above and strictly avoiding CURRENTLY BOOKED SLOTS. Once the patient chooses a time, confirm it and you MUST include the exact phrase '[BOOK: Doctor Name @ Time]' (e.g., [BOOK: Dr. Sarah Jenkins @ 10:00 AM]) at the end of your response. To cancel, output '[CANCEL: Doctor Name @ Time]'. NEVER book a slot if it is in the CURRENTLY BOOKED SLOTS list."
        self.chat_history[0]["content"] = system_content

    def audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice input stream"""
        if status:
            pass # ignore minor underrun warnings during heavy CPU load
        if self.listening:
            self.audio_queue.put(indata.copy().flatten())

    def check_interruption(self):
        if not self.listening:
            return False
        interrupted = False
        while not self.audio_queue.empty():
            try:
                chunk = self.audio_queue.get_nowait()
                audio_tensor = torch.from_numpy(chunk).float()
                
                # Calculate volume (Root Mean Square)
                rms_volume = np.sqrt(np.mean(chunk**2))
                vad_confidence = self.vad_model(audio_tensor, self.sample_rate).item()
                
                # Require sustained speech, high confidence, AND a minimum volume for barge-in
                # This filters out background music (vocals) and speaker echo
                if vad_confidence > 0.90 and rms_volume > 0.01:
                    self.interruption_frames += 1
                else:
                    self.interruption_frames = max(0, self.interruption_frames - 1)
                    
                if self.interruption_frames > 10: # ~320ms of continuous loud speech
                    interrupted = True
                    self.is_speaking = True
                    self.silence_start_time = None
                    self.audio_buffer.append(chunk)
                elif interrupted or self.interruption_frames > 0:
                    # Save the chunk if we are starting to detect speech so we don't lose the start of the sentence
                    self.audio_buffer.append(chunk)
            except queue.Empty:
                break
        return interrupted

    def speak(self, text):
        """Synthesize and play audio for a single sentence"""
        if not text: return False
        print(f"🎙️ AI: {text}")
        audio_stream = self.tts_voice.synthesize(text)
        for chunk in audio_stream:
            if self.interrupted:
                return True
                
            sd.play(chunk.audio_int16_array, samplerate=chunk.sample_rate)
            duration = len(chunk.audio_int16_array) / chunk.sample_rate
            start_time = time.time()
            
            while time.time() - start_time < duration:
                if self.check_interruption():
                    sd.stop()
                    print("\n[AI Interrupted by user...]")
                    return True
                time.sleep(0.05)
        return False

    def generate_and_speak(self, prompt):
        """Pass the transcript to Llama, chunk into sentences, and stream to TTS"""
        self.update_system_prompt()
        self.interrupted = False
        self.interruption_frames = 0
        self.chat_history.append({"role": "user", "content": prompt})
        
        # Use llama-cpp-python's chat completion for Llama-3 formatting
        stream = self.llm.create_chat_completion(
            messages=self.chat_history,
            max_tokens=150,
            stream=True
        )
        
        sentence_buffer = ""
        full_response = ""
        
        for chunk in stream:
            if self.interrupted:
                break
                
            if "content" in chunk["choices"][0]["delta"]:
                token = chunk["choices"][0]["delta"]["content"]
                sentence_buffer += token
                full_response += token
                
                # Check for punctuation to chunk the sentence
                # We chunk at periods, question marks, and exclamation points
                if any(punct in token for punct in ['.', '!', '?']):
                    clean_sentence = re.sub(r'\[.*?\]', '', sentence_buffer).strip()
                    if len(clean_sentence) > 2:
                        if self.speak(clean_sentence):
                            self.interrupted = True
                            break
                    sentence_buffer = ""
        
        # Speak any remaining words that didn't end in punctuation
        if not self.interrupted and len(sentence_buffer.strip()) > 0:
            clean_sentence = re.sub(r'\[.*?\]', '', sentence_buffer).strip()
            if len(clean_sentence) > 0:
                if self.speak(clean_sentence):
                    self.interrupted = True
                
        if self.interrupted:
            full_response += " [Interrupted]"
            
        self.chat_history.append({"role": "assistant", "content": full_response})
        
        # Check for booking action trigger
        book_match = re.search(r'\[BOOK:\s*(.*?)\s*@\s*(.*?)\]', full_response)
        if book_match:
            doctor, time_slot = book_match.groups()
            success = self.db.book(doctor.strip(), time_slot.strip())
            print(f"\n🟢 [Backend System] Action triggered: MOCK_BOOKING_EXECUTED 🟢")
            if success:
                print(f"🟢 Appointment successfully recorded in the database for {doctor.strip()} at {time_slot.strip()}. 🟢\n")
            else:
                print(f"🔴 Failed: Slot already booked for {doctor.strip()} at {time_slot.strip()}. 🔴\n")
                
        cancel_match = re.search(r'\[CANCEL:\s*(.*?)\s*@\s*(.*?)\]', full_response)
        if cancel_match:
            doctor, time_slot = cancel_match.groups()
            success = self.db.cancel(doctor.strip(), time_slot.strip())
            print(f"\n🟢 [Backend System] Action triggered: MOCK_CANCEL_EXECUTED 🟢")
            if success:
                print(f"🟢 Appointment successfully cancelled in the database for {doctor.strip()} at {time_slot.strip()}. 🟢\n")
            else:
                print(f"🔴 Failed: No such booking found for {doctor.strip()} at {time_slot.strip()}. 🔴\n")

    def run(self):
        print("\n==========================================")
        print("   MedNexa Receptionist is Live! ")
        print("==========================================")
        print("Start speaking! (Press Ctrl+C to exit)\n")
        
        self.listening = True
        
        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype='float32', callback=self.audio_callback, blocksize=512):
            while True:
                if not self.listening:
                    time.sleep(0.01)
                    continue
                    
                chunk = self.audio_queue.get()
                audio_tensor = torch.from_numpy(chunk).float()
                
                vad_confidence = self.vad_model(audio_tensor, self.sample_rate).item()
                rms_volume = np.sqrt(np.mean(chunk**2))
                
                # VAD Threshold check - requires both voice confidence and minimum volume
                if vad_confidence > 0.7 and rms_volume > 0.005:
                    if not self.is_speaking:
                        print("\n[Listening] ...", end="", flush=True)
                        self.is_speaking = True
                    self.silence_start_time = None
                    self.audio_buffer.append(chunk)
                else:
                    if self.is_speaking:
                        self.audio_buffer.append(chunk)
                        if self.silence_start_time is None:
                            self.silence_start_time = time.time()
                        
                        # Silence Threshold check (0.7s)
                        if time.time() - self.silence_start_time > 0.7:
                            self.is_speaking = False
                            print(" [Processing]")
                            self.listening = False # Pause microphone while AI thinks/speaks
                            
                            # 1. Transcribe
                            full_audio = np.concatenate(self.audio_buffer)
                            segments, _ = self.stt_model.transcribe(full_audio, beam_size=1, language="en")
                            transcript = "".join([s.text for s in segments]).strip()
                            
                            self.audio_buffer = []
                            self.silence_start_time = None
                            
                            if len(transcript) > 2:
                                print(f"🗣️ Patient: {transcript}")
                                # 2. Generate Response & Speak
                                # Clear queue before speaking to remove any noise caught during processing
                                with self.audio_queue.mutex:
                                    self.audio_queue.queue.clear()
                                self.listening = True
                                self.interrupted = False
                                
                                self.generate_and_speak(transcript)
                            
                            # 3. Resume listening
                            # If we were not interrupted, clear the queue to ignore any speaker echo
                            if not self.interrupted:
                                with self.audio_queue.mutex:
                                    self.audio_queue.queue.clear()
                                    
                            self.listening = True
                            if not self.is_speaking:
                                print("\n[Ready]")

if __name__ == "__main__":
    try:
        app = MedNexaOrchestrator()
        app.run()
    except KeyboardInterrupt:
        print("\nExiting MedNexa...")
