import asyncio
import base64
import json
import queue
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyttsx3
import requests
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "gemma4:12b"

PROMPT = (
    "You are a real-time voice assistant describing a live camera "
    "view out loud to a blind person. Speak naturally, the way you'd "
    "quickly describe the scene to someone walking beside you — not "
    "as a list of labels or fragments. "

    "FIRST, check for readable text anywhere in the image. "
    "If readable text is visible, read it exactly as it appears. "
    "Do not summarize, paraphrase, correct, or invent text. "
    "Preserve the original wording as accurately as possible. "
    "If text is visible, output it first using exactly: "
    "\"text: <exact visible text>\" "

    "If there is no readable text, describe the scene in ONE short, "
    "natural sentence, focused on people, movement, obstacles, and "
    "hazards. Say what a person is doing, not just that a person "
    "exists — mention if they are walking, sitting, waving, "
    "carrying something, or facing you. Include position (left, "
    "right, ahead) or distance (near, far) only when it matters for "
    "safety or orientation. Keep it under about 15 words. "

    "Only report what is clearly visible right now. "
    "Never guess. Never hallucinate text or details. "
    "Do not repeat the same sentence if nothing has changed. "

    "Output only the single line, in plain natural language, inside "
    "double quotes. No lists, no labels, no explanations, no "
    "introductions. "

    "Examples: "
    "\"text: mom: when are you coming home\" "
    "\"A person is walking toward you on the left, fairly close.\" "
    "\"Someone is sitting at a desk typing, straight ahead.\" "
    "\"A car is approaching from the front with its headlights on.\" "
    "\"There are stairs going down just ahead.\" "

    "If there is nothing important to report, output \"clear\"."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[AccessAI] Server starting...")
    yield
    print("[AccessAI] Server shutting down...")
    speech.stop()


app = FastAPI(
    title="AccessAI Vision Server",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class SpeechEngine:
    def __init__(self, rate=175, volume=1.0):
        self.q = queue.Queue()
        self.running = True
        self.rate = rate
        self.volume = volume
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def speak(self, text):
        if text:
            self.q.put(text)

    def stop(self):
        self.running = False
        self.q.put(None)

    def _loop(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
        except Exception as e:
            print(f"[TTS] initialization failed: {e}")
            return

        while self.running:
            text = self.q.get()
            if text is None:
                break

            try:
                print(f"[TTS] {text}")
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"[TTS] error: {e}")

        try:
            engine.stop()
        except Exception:
            pass


speech = SpeechEngine()
analysis_lock = threading.Lock()

last_spoken = ""
last_spoken_at = 0.0
REPEAT_AFTER = 15.0
MIN_SPEECH_GAP = 1.5


def parse_result(result: str) -> list[str]:
    lines = []

    for line in result.splitlines():
        line = line.strip()
        if not line:
            continue

        line = re.sub(r"^[\-\*\u2022]+\s*", "", line)
        line = line.strip("\"' ")

        if line:
            lines.append(line)

    return lines


def clean_result(result: str) -> str:
    lines = parse_result(result)
    if not lines:
        return "clear"
    return "\n".join(lines[:4])


def speech_text(result: str) -> str | None:
    global last_spoken, last_spoken_at

    lines = parse_result(result)
    if not lines:
        return None

    # Text has priority over scene descriptions.
    text_lines = [
        x for x in lines
        if x.lower().startswith("text:")
    ]

    candidates = text_lines if text_lines else lines

    cleaned = []
    for candidate in candidates:
        candidate = re.sub(
            r"^text:\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()

        if candidate and candidate.lower() != "clear":
            cleaned.append(candidate)

    if not cleaned:
        return None

    # Speak every reported line, not just the first one.
    full_text = ". ".join(cleaned)

    normalized = re.sub(r"\s+", " ", full_text.lower()).strip()
    now = time.time()

    if now - last_spoken_at < MIN_SPEECH_GAP:
        return None

    if normalized == last_spoken and now - last_spoken_at < REPEAT_AFTER:
        return None

    last_spoken = normalized
    last_spoken_at = now
    return full_text


def analyze_image(jpeg_bytes: bytes) -> tuple[str, float]:
    start = time.time()

    image = cv2.imdecode(
        np.frombuffer(jpeg_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError("Invalid JPEG frame")

    height, width = image.shape[:2]

    # Smaller = faster to encode and prefill, at some cost to how
    # legible small text is for the "text:" OCR path. 384 is a
    # reasonable middle ground; raise it back toward 448-512 if you
    # find it's missing/garbling text more than you'd like.
    max_width = 384
    if width > max_width:
        scale = max_width / width
        image = cv2.resize(
            image,
            (max_width, int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    ok, buffer = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )

    if not ok:
        raise RuntimeError("Could not encode image")

    image_b64 = base64.b64encode(buffer).decode("utf-8")

    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": [image_b64],
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.1,
            "num_predict": 45,
        },
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()

    data = response.json()
    result = clean_result(data.get("response", ""))

    latency = time.time() - start
    return result, latency


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
async def health():
    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=3,
        )
        ollama_ok = response.ok
    except Exception:
        ollama_ok = False

    return {
        "status": "ok",
        "ollama": ollama_ok,
        "model": MODEL,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    print("[WS] browser connected")

    try:
        await websocket.send_json({
            "type": "status",
            "message": f"Connected — using {MODEL}",
        })

        while True:
            # receive_bytes() raises WebSocketDisconnect for us when the
            # client goes away, instead of silently spinning forever.
            jpeg_bytes = await websocket.receive_bytes()

            if not jpeg_bytes:
                continue

            # Never run two Gemma requests at the same time.
            if not analysis_lock.acquire(blocking=False):
                await websocket.send_json({
                    "type": "busy",
                })
                continue

            try:
                result, latency = await asyncio.to_thread(
                    analyze_image,
                    jpeg_bytes,
                )

                await websocket.send_json({
                    "type": "result",
                    "text": result,
                    "latency": round(latency, 2),
                })

                spoken = speech_text(result)

                if spoken:
                    # Brave's native Linux speech-dispatcher bridge
                    # proved unreliable (synthesis-failed) even with
                    # the right packages installed, so the confirmed
                    # working pyttsx3/espeak-ng path is the single
                    # voice source. The browser still receives the
                    # "speech" message for the on-screen history log
                    # and the Test Voice button, but no longer speaks
                    # it automatically (see index.html) to avoid two
                    # voices overlapping.
                    speech.speak(spoken)

                    await websocket.send_json({
                        "type": "speech",
                        "text": spoken,
                    })

            except requests.exceptions.ConnectionError:
                await websocket.send_json({
                    "type": "error",
                    "message": "Cannot reach Ollama. Run: ollama serve",
                })

            except requests.exceptions.HTTPError as e:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Ollama HTTP error: {e}",
                })

            except WebSocketDisconnect:
                # The client is already gone — there is no socket left
                # to report an error to. Let this propagate to the
                # outer handler instead of trying (and failing) to
                # send another message on a dead connection.
                raise

            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "message": str(e),
                })

            finally:
                analysis_lock.release()

    except WebSocketDisconnect:
        print("[WS] browser disconnected")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
    )