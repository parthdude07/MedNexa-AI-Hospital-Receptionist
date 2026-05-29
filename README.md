# MedNexa — Open Source AI Hospital Receptionist

## Overview

MedNexa is an open-source AI-powered voice receptionist system designed specifically for hospitals, clinics, and healthcare centers.

The system can automatically answer incoming phone calls, handle common patient queries, book appointments, provide hospital information, and transfer calls to a human receptionist whenever necessary.

MedNexa aims to reduce receptionist workload, minimize missed calls, improve patient support availability, and provide a low-cost self-hosted alternative to expensive cloud-based voice agents.

---

# Problem Statement

Hospitals and clinics often face problems such as:

- Missed patient calls
- Overloaded reception desks
- Repetitive queries consuming staff time
- Long waiting times during peak hours
- Lack of 24/7 call support
- Difficulty managing multilingual callers

Most patient calls are repetitive and structured:
- Doctor availability
- OPD timings
- Appointment booking
- Department routing
- Consultation fees
- Emergency contacts

MedNexa automates these repetitive workflows while still allowing seamless human assistance when needed.

---

# Key Features

## 📞 Automatic Call Answering
The AI receptionist can receive and answer incoming calls automatically without requiring human intervention.

---

## 🗣️ Natural Voice Conversation
Supports real-time voice interaction in multiple languages such as:
- English
- Hindi
- Marathi

The AI communicates naturally with patients and visitors.

---

## 📅 Appointment Booking
Patients can:
- Book appointments
- Reschedule appointments
- Cancel appointments
- Check doctor availability

The system can integrate with hospital scheduling systems and databases.

---

## 🏥 Hospital Information Assistant
Provides instant responses to common hospital queries such as:
- OPD timings
- Department information
- Doctor schedules
- Consultation fees
- Hospital address and directions
- Visiting hours

---

## 👨‍⚕️ Human Receptionist Handoff
If the AI detects:
- emergencies
- angry/frustrated callers
- complex conversations
- unsupported requests

the call can be automatically transferred to a human receptionist or operator.

---

## 🌐 Multilingual Support
Designed for Indian hospitals with support for regional languages and mixed-language conversations.

---

## 🔒 Privacy-Friendly Self-Hosted System
Unlike many cloud AI services, MedNexa can run fully on local infrastructure using open-source tools, helping hospitals maintain better data privacy and control.

---

# Edge CPU Deployment Blueprint

One of the core technical challenges of MedNexa is running a real-time conversational voice AI entirely on a standard CPU without a dedicated GPU, while keeping latency under 1.5 to 2 seconds to ensure a seamless phone call experience. 

To achieve this "perceived" zero latency on standard hardware (like an Intel Core i3/i5, Intel N100 mini-PC, or Raspberry Pi 5), the system ruthlessly optimizes for **low latency** and **memory bandwidth**.

### The CPU-Optimized Tech Stack

Every component of the architecture is selected for its C/C++ optimized performance:

*   **Speech-to-Text (STT):** `whisper.cpp` (using `tiny` or `base` models) or **Vosk** for offline, real-time telephony streaming.
*   **AI Conversation Engine (LLM):** `llama.cpp` using highly quantized Small Language Models (SLMs) in GGUF format (Q4_K_M or Q8_0). Targets include **Llama-3.2-1B**, **Llama-3.2-3B**, or **Qwen-2.5-1.5B**.
*   **Text-to-Speech (TTS):** **Piper TTS** for exceptionally fast inference on edge devices with human-like voice quality.

### Streaming Pipeline Architecture

To eliminate unacceptable delays waiting for the LLM to finish generation, MedNexa employs a **Streaming Pipeline**:

1.  **Voice Activity Detection (VAD):** **Silero VAD** instantly detects when the patient stops speaking to cut the audio feed and send it to STT.
2.  **Sentence-Level Chunking (LLM to TTS):** The LLM streams its output. As soon as a chunk with punctuation is generated, it is instantly sent to Piper TTS to start speaking while the next chunk generates in the background.
3.  **Filler Words (The Receptionist Hack):** For operations requiring backend processing (e.g., checking database for doctor availability), the system instantly plays pre-recorded audio ("Let me check that for you..." or keyboard typing sounds) to buy 2-3 seconds of processing time.

### Minimum Hardware Baseline

For small/medium clinics deploying MedNexa as an "Edge Node":

*   **Processor:** Intel N100 or any modern 4-core CPU (Intel i3/Ryzen 3).
*   **RAM:** 8GB to 16GB of fast RAM (DDR4/DDR5 in dual-channel configuration) to maximize memory bandwidth for LLM generation.
*   **Storage:** NVMe SSD for fast model loading.

---

# System Architecture

```text
Patient Calls Hospital
        ↓
Asterisk / FreeSWITCH
        ↓
Voice Processing Pipeline
        ↓
Speech-to-Text (Whisper)
        ↓
AI Conversation Engine (Local LLM)
        ↓
Text-to-Speech (Piper TTS)
        ↓
AI Voice Response
        ↓
Transfer to Human Receptionist if Required