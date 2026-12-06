"""
Speech to Text backend (one file): FastAPI + PostgreSQL + faster-whisper (open source, CPU).

The browser microphone streams 16 kHz mono int16 audio over a WebSocket.
The server cuts the audio into sentences on silence, shows a live preview while you
speak, and sends the final text for each sentence.

Run:  python main.py
"""
import asyncio
import gc
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import psycopg2
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PORT = int(os.getenv("PORT", "8000"))
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:123456@localhost:5432/whisperdb")
DB_SSL = os.getenv("DB_SSL", "false").lower() == "true"

# ---------------- Whisper settings ----------------
MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
CPU_THREADS = int(os.getenv("CPU_THREADS", "4"))
SAMPLE_RATE = 16000

INTERIM_EVERY_SEC = 0.7   # how often the grey live preview refreshes
FIRST_INTERIM_SEC = 1.2   # first preview appears after this much speech
SILENCE_END_SEC = 0.7     # this much silence = sentence finished
MAX_UTTERANCE_SEC = 20    # force-finish very long sentences
MIN_SPEECH_SEC = 0.4      # ignore clicks and tiny sounds
PREROLL_SEC = 0.5         # keep a little audio from before speech starts
VOICE_RMS = float(os.getenv("VOICE_RMS", "0.012"))  # raise this if background noise counts as speech

# English is chosen only if it clearly beats Hindi for the sentence.
EN_RATIO_THRESHOLD = float(os.getenv("EN_RATIO_THRESHOLD", "0.75"))

# Whisper copies the SCRIPT style of this prompt: Hindi words in Devanagari, English words in
# Latin letters. It is a plain word list on purpose. A full sentence makes Whisper repeat it.
HINGLISH_PROMPT = "स्कूल, class, homework, मीटिंग, project, ठीक है, okay, WhatsApp।"


def remove_prompt_leak(text: str) -> str:
    """Safety net: drop the prompt if Whisper echoes it back."""
    for piece in (HINGLISH_PROMPT, HINGLISH_PROMPT.rstrip("।")):
        text = text.replace(piece, "")
    return " ".join(text.split()).strip()


# ---------------- Model (loads in the background) ----------------
model = None
model_error = None
model_lock = threading.Lock()  # one transcription at a time


def load_model():
    global model, model_error
    try:
        from faster_whisper import WhisperModel

        print(f"Loading Whisper model '{MODEL_SIZE}' (the first run downloads it, please wait)...")
        model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8",
                             cpu_threads=CPU_THREADS, num_workers=1)
        gc.collect()
        print("Whisper model ready.")
    except Exception as e:
        model_error = str(e)
        print("Failed to load Whisper model:", e)


def pick_language(audio: np.ndarray) -> str:
    """'en' for clearly English audio, otherwise 'hi' (Hindi or Hindi+English mix).
    Only Hindi and English are compared, so Hindi is never mistaken for Urdu etc."""
    try:
        if hasattr(model, "detect_language"):  # newer faster-whisper
            _, _, probs = model.detect_language(audio)
        else:  # older faster-whisper (1.0.x): language info comes back before decoding starts
            _, info = model.transcribe(audio, language=None, beam_size=1, without_timestamps=True)
            probs = info.all_language_probs
        p = dict(probs)
        p_hi, p_en = float(p.get("hi", 0.0)), float(p.get("en", 0.0))
        ratio = p_en / (p_en + p_hi + 1e-9)
        return "en" if ratio >= EN_RATIO_THRESHOLD else "hi"
    except Exception as e:
        print("language detection failed, using hi:", e)
        return "hi"


def transcribe_audio(audio: np.ndarray, beam_size: int, lang=None, final: bool = False):
    with model_lock:
        if lang is None:
            lang = pick_language(audio)
        segments, _ = model.transcribe(
            audio,
            language=lang,
            beam_size=beam_size,
            vad_filter=False,
            without_timestamps=not final,
            condition_on_previous_text=False,
            initial_prompt=HINGLISH_PROMPT if lang == "hi" else None,
        )
        text = remove_prompt_leak(" ".join(s.text.strip() for s in segments))
    return text, lang


def pcm16_to_float(buf: bytearray) -> np.ndarray:
    return np.frombuffer(bytes(buf), dtype=np.int16).astype(np.float32) / 32768.0


# ---------------- Database ----------------
def run_query(sql, params=(), fetch="all"):
    kwargs = {"sslmode": "require"} if DB_SSL else {}
    conn = psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor, **kwargs)
    try:
        with conn, conn.cursor() as cur:  # `with conn` commits on success
            cur.execute(sql, params)
            if fetch == "all":
                return cur.fetchall()
            if fetch == "one":
                return cur.fetchone()
            return cur.rowcount
    finally:
        conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    run_query(
        """
        CREATE TABLE IF NOT EXISTS whisper_transcriptions (
            id SERIAL PRIMARY KEY,
            text TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        fetch=None,
    )
    threading.Thread(target=load_model, daemon=True).start()
    print(f"Server running on http://localhost:{PORT}")
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"ok": True, "model_ready": model is not None, "model": MODEL_SIZE, "error": model_error}


# ---------------- CRUD ----------------
class TextBody(BaseModel):
    text: str


def clean(body: TextBody) -> str:
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    return text


@app.get("/api/transcriptions")
def list_transcriptions():
    return run_query("SELECT * FROM whisper_transcriptions ORDER BY created_at DESC")


@app.post("/api/transcriptions", status_code=201)
def create_transcription(body: TextBody):
    return run_query("INSERT INTO whisper_transcriptions (text) VALUES (%s) RETURNING *",
                     (clean(body),), fetch="one")


@app.put("/api/transcriptions/{item_id}")
def update_transcription(item_id: int, body: TextBody):
    row = run_query(
        "UPDATE whisper_transcriptions SET text = %s, updated_at = NOW() WHERE id = %s RETURNING *",
        (clean(body), item_id), fetch="one")
    if not row:
        raise HTTPException(status_code=404, detail="Not found")
    return row


@app.delete("/api/transcriptions/{item_id}")
def delete_transcription(item_id: int):
    count = run_query("DELETE FROM whisper_transcriptions WHERE id = %s", (item_id,), fetch=None)
    if not count:
        raise HTTPException(status_code=404, detail="Not found")
    return {"ok": True}


# ---------------- Real-time transcription over WebSocket ----------------
@app.websocket("/ws/transcribe")
async def transcribe_ws(ws: WebSocket):
    await ws.accept()

    if model is None:
        msg = (f"Speech model failed to load: {model_error}" if model_error
               else "The speech model is still loading on the server. Try again in a minute.")
        await ws.send_text(json.dumps({"error": msg}))
        await ws.close()
        return

    buf = bytearray()
    has_speech = False
    silence_samples = 0
    samples_since_interim = 0
    last_interim = ""
    sentence_lang = None
    redetected = False
    gen = 0
    interim_task = None

    async def send(kind: str, text: str, lang: str = ""):
        await ws.send_text(json.dumps({"type": kind, "text": text, "language": lang}))

    async def run_interim(audio, my_gen, lang):
        nonlocal last_interim, sentence_lang
        try:
            text, used = await asyncio.to_thread(transcribe_audio, audio, 1, lang, False)
            if my_gen != gen:
                return
            sentence_lang = used
            if text and text != last_interim:
                last_interim = text
                await send("interim", text, used)
        except Exception as e:
            print("interim error:", e)

    async def finish_sentence():
        nonlocal buf, has_speech, silence_samples, samples_since_interim
        nonlocal last_interim, sentence_lang, redetected, gen
        if interim_task is not None and not interim_task.done():
            await interim_task
        gen += 1
        audio = pcm16_to_float(buf)
        buf, has_speech, silence_samples = bytearray(), False, 0
        samples_since_interim, last_interim = 0, ""
        sentence_lang, redetected = None, False
        if len(audio) < MIN_SPEECH_SEC * SAMPLE_RATE:
            await send("interim", "")
            return
        text, lang = await asyncio.to_thread(transcribe_audio, audio, 3, None, True)
        if text:
            await send("final", text, lang)
        else:
            await send("interim", "")

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return

            if msg.get("text") == "stop":
                if has_speech:
                    await finish_sentence()
                await ws.send_text(json.dumps({"type": "done"}))
                await ws.close()
                return

            data = msg.get("bytes")
            if not data:
                continue

            chunk = np.frombuffer(data, dtype=np.int16)
            n = len(chunk)
            rms = float(np.sqrt(np.mean((chunk.astype(np.float32) / 32768.0) ** 2))) if n else 0.0
            buf.extend(data)

            if rms >= VOICE_RMS:
                has_speech = True
                silence_samples = 0
            else:
                silence_samples += n

            if not has_speech:
                keep = int(PREROLL_SEC * SAMPLE_RATE) * 2
                if len(buf) > keep:
                    del buf[: len(buf) - keep]
                continue

            samples_since_interim += n
            total_sec = len(buf) / 2 / SAMPLE_RATE

            if silence_samples >= SILENCE_END_SEC * SAMPLE_RATE or total_sec >= MAX_UTTERANCE_SEC:
                await finish_sentence()
            elif (
                total_sec >= FIRST_INTERIM_SEC
                and samples_since_interim >= INTERIM_EVERY_SEC * SAMPLE_RATE
                and (interim_task is None or interim_task.done())
            ):
                samples_since_interim = 0
                lang = sentence_lang
                if sentence_lang is not None and not redetected and total_sec >= 2.5:
                    redetected, lang = True, None  # re-check the language with more audio
                interim_task = asyncio.create_task(run_interim(pcm16_to_float(buf), gen, lang))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("websocket error:", e)
        try:
            await ws.send_text(json.dumps({"error": f"Transcription error: {e}"}))
        except Exception:
            pass


# ---------------- Serve the built frontend (for deployment) ----------------
DIST = BASE_DIR.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
