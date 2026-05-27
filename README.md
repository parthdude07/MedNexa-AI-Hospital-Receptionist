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

# Edge Device Deployment (Future Vision)

One of the long-term goals of MedNexa is to support fully offline edge-device deployment without requiring cloud hosting or expensive server infrastructure.

The system will be optimized to run on compact local hardware such as:
- Raspberry Pi
- NVIDIA Jetson devices
- Mini PCs
- Local hospital servers

This will allow hospitals and clinics to deploy the AI receptionist entirely on-premise with:
- lower operational costs
- improved privacy
- reduced internet dependency
- better reliability in low-connectivity areas

Future edge-specific optimizations may include:
- lightweight local LLMs
- quantized speech models
- offline multilingual support
- low-power inference pipelines
- plug-and-play deployment kits

The vision is to create a portable AI receptionist appliance that hospitals can deploy locally without needing continuous cloud hosting or expensive API services.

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