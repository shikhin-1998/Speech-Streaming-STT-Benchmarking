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

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("connection open")

    # Google STT config - expects 16kHz LINEAR16 mono
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="en-US",
        enable_speaker_diarization=False,
        enable_automatic_punctuation=True,
    )
    streaming_config = speech.StreamingRecognitionConfig(
        config=config,
        interim_results=True,
        single_utterance=False
    )

    audio_queue = queue.Queue()
    result_queue = queue.Queue()

    def request_generator():
        """
        Sync generator consumed by Google STT. Sends short silence if queue idle.
        Terminates when None is read from audio_queue.
        """
        try:
            while True:
                try:
                    chunk = audio_queue.get(timeout=1.0)
                except queue.Empty:
                    # keep-alive silence
                    yield speech.StreamingRecognizeRequest(audio_content=SILENCE_100MS)
                    continue

                if chunk is None:
                    break
                yield speech.StreamingRecognizeRequest(audio_content=chunk)
        except Exception as ex:
            result_queue.put({"error": f"request_generator error: {ex}"})

    def recognize():
        """
        Runs in background thread; pushes transcript dicts to result_queue.
        """
        try:
            print("Starting Google STT (background thread)")
            responses = client.streaming_recognize(
                config=streaming_config,
                requests=request_generator()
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

    # start STT thread
    stt_thread = threading.Thread(target=recognize, daemon=True)
    stt_thread.start()

    # async task to forward results from result_queue to websocket
    async def send_results_to_ws():
        loop = asyncio.get_running_loop()
        while True:
            item = await loop.run_in_executor(None, result_queue.get)
            if item is None:
                break
            if isinstance(item, dict) and "error" in item:
                print("Forwarding error to client:", item["error"])
                try:
                    await ws.send_text(json.dumps({"type": "error", "message": item["error"]}))
                except Exception as e:
                    print("Failed sending error:", e)
                    break
            else:
                # normal transcript
                try:
                    # echo on server console too
                    print("Forwarding transcript to client:", item)
                    await ws.send_text(json.dumps({"type": "transcript", **item}))
                except Exception as e:
                    print("Failed sending transcript:", e)
                    break

    send_task = asyncio.create_task(send_results_to_ws())

    # receive loop: accept audio bytes, push to audio_queue
    try:
        while True:
            data = await ws.receive_bytes()
            # debug
            print(f"Received chunk: {len(data)} bytes")
            if data == b"__END__":
                audio_queue.put(None)
                break

            # push chunk to google request generator
            audio_queue.put(data)

    except Exception as e:
        print("WebSocket receive error:", e)
        audio_queue.put(None)
        result_queue.put(None)

    # wait for background thread and sender task
    try:
        stt_thread.join(timeout=5.0)
    except Exception:
        pass

    await send_task
    print("connection closed")
