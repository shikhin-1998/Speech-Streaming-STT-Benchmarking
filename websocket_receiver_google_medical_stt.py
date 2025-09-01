import os
import asyncio
import json
import threading
import queue
import time
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from google.cloud import speech_v1p1beta1 as speech

# <-- set your service account JSON path -->
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/home/shikhin/SETHU_AI/Speech-Streaming-STT-Benchmarking/setu-ai-ai-vaid-stt-api-43e863f0a2e0.json"

app = FastAPI(title="Medical Speech-to-Text API", version="1.0.0")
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


def make_medical_streaming_config():
    """
    Create streaming configuration specifically for medical transcription.
    Uses the medical model which is optimized for healthcare terminology.
    """
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="en-US",
        
        # Enable medical model for healthcare-specific terminology
        model="medical_dictation",
        # Alternative models you can try:
        # model="medical_conversation" - for doctor-patient conversations
        # model="latest_long" - for general long-form audio
        
        # Basic transcription settings
        enable_automatic_punctuation=True,
        profanity_filter=False,  # Usually disabled for medical use
        
        # Enhanced features (check compatibility with medical model)
        use_enhanced=True,
        enable_word_time_offsets=True,
        enable_word_confidence=True,
        
        # Speaker diarization (disabled by default)
        enable_speaker_diarization=False,
        
        # Speech contexts for medical terminology
        speech_contexts=[
            speech.SpeechContext(
                phrases=[
                    # Common medical terms to boost recognition
                    "hypertension", "diabetes", "pneumonia", "cardiovascular",
                    "respiratory", "gastrointestinal", "neurological",
                    "dermatological", "orthopedic", "oncology",
                    "mg", "ml", "mcg", "units", "dosage", "prescription",
                    "blood pressure", "heart rate", "temperature",
                    "patient", "diagnosis", "treatment", "medication",
                    "symptoms", "vital signs", "medical history",
                    "doctor", "nurse", "clinic", "hospital", "therapy"
                ]
            )
        ]
    )
    
    return speech.StreamingRecognitionConfig(
        config=config,
        interim_results=True,
        single_utterance=False
    )


@app.websocket("/medical-stt")
async def medical_websocket_endpoint(ws: WebSocket):
    """
    WebSocket endpoint for medical speech-to-text streaming.
    Receives audio chunks and returns medical transcription results.
    """
    await ws.accept()
    print("Medical STT connection established")

    audio_queue = queue.Queue()
    result_queue = queue.Queue()
    rolling_buffer = []  # store last BUFFER_SECONDS of audio

    stop_event = threading.Event()

    def request_generator(local_audio_queue, use_buffer=False):
        """
        Sync generator consumed by Google Medical STT.
        Can start with buffered audio if rollover.
        """
        try:
            if use_buffer:
                print("Using audio buffer for session rollover")
                for chunk in list(rolling_buffer):
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)

            while not stop_event.is_set():
                try:
                    chunk = local_audio_queue.get(timeout=1.0)
                except queue.Empty:
                    # Send silence to keep connection alive
                    yield speech.StreamingRecognizeRequest(audio_content=SILENCE_100MS)
                    continue

                if chunk is None:
                    break

                # add to rolling buffer for session rollover
                rolling_buffer.append(chunk)
                max_chunks = int((BUFFER_SECONDS * 16000) / max(len(chunk), 1))
                if len(rolling_buffer) > max_chunks:
                    rolling_buffer.pop(0)

                yield speech.StreamingRecognizeRequest(audio_content=chunk)

        except Exception as ex:
            print(f"Request generator error: {ex}")
            result_queue.put({"error": f"request_generator error: {ex}"})

    def medical_recognize(local_audio_queue, use_buffer=False):
        """
        Runs medical STT in background thread; pushes transcript dicts to result_queue.
        """
        try:
            print("Starting Google Medical STT session (background thread)")
            responses = client.streaming_recognize(
                config=make_medical_streaming_config(),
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
                
                # Extract word-level information for medical transcription
                words_info = []
                if hasattr(alt, 'words') and alt.words:
                    for word in alt.words:
                        word_info = {
                            "word": word.word,
                            "start_time": word.start_time.total_seconds() if word.start_time else 0,
                            "end_time": word.end_time.total_seconds() if word.end_time else 0,
                            "confidence": getattr(word, "confidence", 0.0)
                        }
                        words_info.append(word_info)
                
                print(f"[Medical STT] transcript: {transcript} | final: {is_final} | conf: {confidence}")
                
                result_data = {
                    "transcript": transcript,
                    "is_final": is_final,
                    "confidence": float(confidence),
                    "words": words_info,
                    "model": "medical_dictation"
                }
                
                result_queue.put(result_data)
                
        except Exception as e:
            print("Medical STT thread exception:", e)
            result_queue.put({"error": f"Medical STT error: {e}"})
        finally:
            result_queue.put(None)
            print("Medical STT thread finished")

    async def manage_medical_sessions():
        """
        Manage rolling Google Medical STT sessions to avoid 305s timeout.
        Implements session rollover with audio buffer continuity.
        """
        session_id = 1
        while not stop_event.is_set():
            local_queue = queue.Queue()
            
            # spawn Medical STT thread
            print(f"Starting medical STT session {session_id}")
            stt_thread = threading.Thread(
                target=medical_recognize, 
                args=(local_queue, session_id > 1), 
                daemon=True
            )
            stt_thread.start()

            start_time = time.time()

            # Run session for SESSION_TTL - BUFFER_SECONDS to allow clean rollover
            while time.time() - start_time < SESSION_TTL - BUFFER_SECONDS:
                try:
                    chunk = await asyncio.get_running_loop().run_in_executor(
                        None, lambda: audio_queue.get(timeout=1.0)
                    )
                    local_queue.put(chunk)
                except queue.Empty:
                    continue
                except Exception as e:
                    print("Audio transfer error:", e)
                    break

                if chunk is None:
                    local_queue.put(None)
                    stop_event.set()
                    break

            # Session rollover
            if not stop_event.is_set():
                print(f"Rolling over medical STT session {session_id} -> {session_id + 1}")
                local_queue.put(None)
                stt_thread.join(timeout=3.0)
                session_id += 1
            else:
                local_queue.put(None)
                stt_thread.join(timeout=3.0)
                break

    async def send_medical_results_to_ws():
        """
        Forward medical transcription results from result_queue to WebSocket client.
        """
        loop = asyncio.get_running_loop()
        while not stop_event.is_set():
            try:
                item = await loop.run_in_executor(
                    None, lambda: result_queue.get(timeout=1.0)
                )
            except queue.Empty:
                continue
                
            if item is None:
                continue
                
            if isinstance(item, dict) and "error" in item:
                print("Forwarding medical STT error to client:", item["error"])
                try:
                    await ws.send_text(json.dumps({
                        "type": "error", 
                        "message": item["error"],
                        "model": "medical"
                    }))
                except Exception as e:
                    print("Failed sending error:", e)
                    break
            else:
                try:
                    print("Forwarding medical transcript to client:", item.get("transcript", ""))
                    await ws.send_text(json.dumps({"type": "transcript", **item}))
                except Exception as e:
                    print("Failed sending transcript:", e)
                    break

    # Start background tasks
    send_task = asyncio.create_task(send_medical_results_to_ws())
    session_task = asyncio.create_task(manage_medical_sessions())

    # Main receive loop: accept audio bytes, push to audio_queue
    try:
        while True:
            try:
                data = await ws.receive_bytes()
                print(f"Received medical audio chunk: {len(data)} bytes")
                
                if data == b"__END__":
                    print("Received END signal, closing medical STT session")
                    audio_queue.put(None)
                    break
                    
                audio_queue.put(data)
                
            except WebSocketDisconnect:
                print("WebSocket disconnected")
                break
            except Exception as e:
                print(f"WebSocket receive error: {e}")
                break
                
    except Exception as e:
        print("Main loop error:", e)
    finally:
        # Cleanup
        audio_queue.put(None)
        result_queue.put(None)
        stop_event.set()
        
        # Wait for tasks to complete
        try:
            await asyncio.wait_for(session_task, timeout=5.0)
            await asyncio.wait_for(send_task, timeout=5.0)
        except asyncio.TimeoutError:
            print("Tasks did not complete within timeout")
            
        print("Medical STT connection closed")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "service": "Medical Speech-to-Text",
        "model": "medical_dictation"
    }


@app.get("/models")
async def available_models():
    """Return available medical STT models"""
    return {
        "available_models": [
            {
                "name": "medical_dictation",
                "description": "Optimized for medical dictation and clinical notes",
                "use_case": "Single speaker medical dictation"
            },
            {
                "name": "medical_conversation", 
                "description": "Optimized for doctor-patient conversations",
                "use_case": "Multi-speaker medical conversations"
            }
        ],
        "current_model": "medical_dictation"
    }


if __name__ == "__main__":
    print("Starting Medical Speech-to-Text FastAPI server...")
    print("Available endpoints:")
    print("  - WebSocket: ws://localhost:8000/medical-stt")
    print("  - Health: http://localhost:8000/health")
    print("  - Models: http://localhost:8000/models")
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )