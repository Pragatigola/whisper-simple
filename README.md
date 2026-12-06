---
title: Speech to Text Hindi English
emoji: 🎤
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Speech to Text (Hindi + English) — React + Python + Whisper

One-page app. Speak Hindi, English, or both. Hindi words appear in Devanagari, English words in English.
Everything is saved in PostgreSQL, with create / read / edit / delete.

- **Speech-to-text:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (open source Whisper, runs on CPU)
- **Backend:** Python, FastAPI, PostgreSQL (`backend/main.py`, one file)
- **Frontend:** React + Vite (`frontend/src/App.jsx`, one file)

## How it works

Browser mic -> 16 kHz audio over WebSocket -> server cuts it into sentences when you pause ->
grey live preview while you speak -> final text for each sentence -> saved when you press Stop.

## Run locally (Windows, VS Code)

Needs: Python 3.10+, Node.js 18+, PostgreSQL (pgAdmin).

1. Create an empty database called `whisperdb` in pgAdmin.
2. Backend (VS Code terminal 1):
   ```powershell
   cd backend
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   copy .env.example .env
   notepad .env
   python main.py
   ```
   Set `DATABASE_URL` in `.env` to your PostgreSQL password. Wait for `Whisper model ready.`
   The first run downloads the model (about 500 MB for `small`).
3. Frontend (VS Code terminal 2):
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
4. Open http://localhost:5173 in Chrome or Edge, allow the microphone, and click **Start speaking**.

## Deploy (Hugging Face Spaces, Docker)

The `Dockerfile` builds the React app, installs Python packages and downloads the Whisper model.
Set these as **Secrets** in the Space: `DATABASE_URL` (a hosted PostgreSQL URL) and `DB_SSL=true`.
