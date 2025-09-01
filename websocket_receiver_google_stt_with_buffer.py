import os
import asyncio
import json
import threading
import queue
import time
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from google.cloud import speech_v1p1beta1 as speech

# <-- set your service account JSON path -->
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/home/shikhin/SETHU_AI/Speech-Streaming-STT-Benchmarking/setu-ai-ai-vaid-stt-api-43e863f0a2e0.json"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = speech.SpeechClient()

# 100 ms silence at 16 kHz int16
SILENCE_100MS = (np.zeros(int(16000 * 0.1), dtype=np.int16)).tobytes()

# Google session TTL (5 min hard limit)
SESSION_TTL = 305
BUFFER_SECONDS = 5  # keep last 5s audio for rollover


def make_streaming_config():
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="en-US",
        enable_speaker_diarization=False,
        enable_automatic_punctuation=True,
    )
    return speech.StreamingRecognitionConfig(
        config=config,
        interim_results=True,
        single_utterance=False
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("connection open")

    audio_queue = queue.Queue()
    result_queue = queue.Queue()
    rolling_buffer = []  # store last BUFFER_SECONDS of audio

    stop_event = threading.Event()

    def request_generator(local_audio_queue, use_buffer=False):
        """
        Sync generator consumed by Google STT.
        Can start with buffered audio if rollover.
        """
        try:
            if use_buffer:
                for chunk in list(rolling_buffer):
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)

            while not stop_event.is_set():
                try:
                    chunk = local_audio_queue.get(timeout=1.0)
                except queue.Empty:
                    yield speech.StreamingRecognizeRequest(audio_content=SILENCE_100MS)
                    continue

                if chunk is None:
                    break

                # add to rolling buffer
                rolling_buffer.append(chunk)
                max_chunks = int((BUFFER_SECONDS * 16000) / len(chunk))
                if len(rolling_buffer) > max_chunks:
                    rolling_buffer.pop(0)

                yield speech.StreamingRecognizeRequest(audio_content=chunk)

        except Exception as ex:
            result_queue.put({"error": f"request_generator error: {ex}"})

    def recognize(local_audio_queue, use_buffer=False):
        """
        Runs in background thread; pushes transcript dicts to result_queue.
        """
        try:
            print("Starting Google STT session (background thread)")
            responses = client.streaming_recognize(
                config=make_streaming_config(),
                requests=request_generator(local_audio_queue, use_buffer=use_buffer)
            )
            for response in responses:
                if not response.results:
                    continue
                result = response.results[0]
                if not result.alternatives:
                    continue
                alt = result.alternatives[0]
                transcript = alt.transcript
                is_final = result.is_final
                confidence = getattr(alt, "confidence", 0.0)
                print(f"[STT] transcript: {transcript} | final: {is_final} | conf: {confidence}")
                result_queue.put({
                    "transcript": transcript,
                    "is_final": is_final,
                    "confidence": float(confidence)
                })
        except Exception as e:
            print("STT thread exception:", e)
            result_queue.put({"error": f"STT error: {e}"})
        finally:
            result_queue.put(None)
            print("STT thread finished")

    async def manage_sessions():
        """
        Manage rolling Google STT sessions to avoid 305s timeout.
        """
        session_id = 1
        while not stop_event.is_set():
            local_queue = queue.Queue()
            # spawn STT thread
            stt_thread = threading.Thread(target=recognize, args=(local_queue, session_id > 1), daemon=True)
            stt_thread.start()

            start_time = time.time()

            while time.time() - start_time < SESSION_TTL - BUFFER_SECONDS:
                try:
                    chunk = await asyncio.get_running_loop().run_in_executor(None, audio_queue.get)
                    local_queue.put(chunk)
                except Exception as e:
                    print("Audio transfer error:", e)
                    break

                if chunk is None:
                    local_queue.put(None)
                    stop_event.set()
                    break

            # rollover
            print(f"Rolling over session {session_id}")
            local_queue.put(None)
            stt_thread.join(timeout=2.0)
            session_id += 1

    async def send_results_to_ws():
        loop = asyncio.get_running_loop()
        while not stop_event.is_set():
            item = await loop.run_in_executor(None, result_queue.get)
            if item is None:
                continue
            if isinstance(item, dict) and "error" in item:
                print("Forwarding error to client:", item["error"])
                try:
                    await ws.send_text(json.dumps({"type": "error", "message": item["error"]}))
                except Exception as e:
                    print("Failed sending error:", e)
                    break
            else:
                try:
                    print("Forwarding transcript to client:", item)
                    await ws.send_text(json.dumps({"type": "transcript", **item}))
                except Exception as e:
                    print("Failed sending transcript:", e)
                    break

    # start tasks
    send_task = asyncio.create_task(send_results_to_ws())
    session_task = asyncio.create_task(manage_sessions())

    # receive loop: accept audio bytes, push to audio_queue
    try:
        while True:
            data = await ws.receive_bytes()
            print(f"Received chunk: {len(data)} bytes")
            if data == b"__END__":
                audio_queue.put(None)
                break
            audio_queue.put(data)
    except Exception as e:
        print("WebSocket receive error:", e)
        audio_queue.put(None)
        result_queue.put(None)
        stop_event.set()

    await session_task
    await send_task
    print("connection closed")
