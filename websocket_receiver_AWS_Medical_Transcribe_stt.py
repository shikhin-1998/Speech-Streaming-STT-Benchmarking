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
import boto3
from amazon_transcribe.client import TranscribeStreamingClient
from amazon_transcribe.handlers import TranscriptResultStreamHandler
from amazon_transcribe.model import TranscriptEvent, TranscriptResultStream
import io

# AWS Configuration - Set your credentials
# Option 1: Set environment variables
# os.environ["AWS_ACCESS_KEY_ID"] = "your_access_key"
# os.environ["AWS_SECRET_ACCESS_KEY"] = "your_secret_key"
# os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

# Option 2: Use AWS CLI configured credentials (recommended)
# Run: aws configure

app = FastAPI(title="AWS Medical Speech-to-Text API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 100 ms silence at 16 kHz int16
SILENCE_100MS = (np.zeros(int(16000 * 0.1), dtype=np.int16)).tobytes()

# AWS Transcribe streaming session limits
SESSION_TTL = 240  # 4 minutes (AWS has 4-hour limit but we refresh for stability)
BUFFER_SECONDS = 5  # keep last 5s audio for rollover


class MedicalTranscriptHandler(TranscriptResultStreamHandler):
    """
    Custom handler for AWS Medical Transcribe streaming results.
    Processes transcription events and forwards them to the result queue.
    """
    def __init__(self, result_queue):
        super().__init__()
        self.result_queue = result_queue

    async def handle_transcript_event(self, transcript_event: TranscriptEvent):
        """Handle incoming transcript events from AWS Medical Transcribe"""
        try:
            results = transcript_event.transcript.results
            for result in results:
                if not result.alternatives:
                    continue
                    
                alternative = result.alternatives[0]
                transcript = alternative.transcript
                is_final = not result.is_partial
                confidence = getattr(alternative, 'confidence', 0.0)
                
                # Extract word-level information
                words_info = []
                if hasattr(alternative, 'items') and alternative.items:
                    for item in alternative.items:
                        if item.type == 'pronunciation':
                            word_info = {
                                "word": item.alternatives[0].content,
                                "start_time": float(item.start_time) if item.start_time else 0,
                                "end_time": float(item.end_time) if item.end_time else 0,
                                "confidence": float(item.alternatives[0].confidence) if hasattr(item.alternatives[0], 'confidence') else 0.0
                            }
                            words_info.append(word_info)
                
                print(f"[AWS Medical] transcript: {transcript} | final: {is_final} | conf: {confidence}")
                
                result_data = {
                    "transcript": transcript,
                    "is_final": is_final,
                    "confidence": float(confidence) if confidence else 0.0,
                    "words": words_info,
                    "model": "medical",
                    "service": "aws_transcribe_medical"
                }
                
                self.result_queue.put(result_data)
                
        except Exception as e:
            print(f"Error handling transcript event: {e}")
            self.result_queue.put({"error": f"Transcript handling error: {e}"})


async def audio_chunk_generator(audio_queue, stop_event, use_buffer=False, rolling_buffer=None):
    """
    Async generator that yields audio chunks for AWS streaming.
    """
    try:
        if use_buffer and rolling_buffer:
            print("Using audio buffer for AWS session rollover")
            for chunk in list(rolling_buffer):
                yield {"AudioEvent": {"AudioChunk": chunk}}
                await asyncio.sleep(0.01)  # Small delay to prevent overwhelming

        while not stop_event.is_set():
            try:
                chunk = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: audio_queue.get(timeout=1.0)
                )
                if chunk is None:
                    break
                    
                yield {"AudioEvent": {"AudioChunk": chunk}}
                await asyncio.sleep(0.01)  # Control streaming rate
                
            except queue.Empty:
                # Send silence to keep stream alive
                yield {"AudioEvent": {"AudioChunk": SILENCE_100MS}}
                await asyncio.sleep(0.1)
                continue
                
    except Exception as e:
        print(f"Audio generator error: {e}")


@app.websocket("/aws-medical-stt")
async def aws_medical_websocket_endpoint(ws: WebSocket):
    """
    WebSocket endpoint for AWS Medical Transcribe streaming.
    Receives audio chunks and returns medical transcription results.
    """
    await ws.accept()
    print("AWS Medical STT connection established")

    audio_queue = queue.Queue()
    result_queue = queue.Queue()
    rolling_buffer = []  # store last BUFFER_SECONDS of audio

    stop_event = threading.Event()

    async def aws_medical_recognize(local_audio_queue, use_buffer=False):
        """
        Run AWS Medical Transcribe streaming in background.
        """
        try:
            print("Starting AWS Medical Transcribe session")
            
            # Create transcribe streaming client
            client = TranscribeStreamingClient(region="us-east-1")  # Change region as needed
            
            # Create audio stream
            stream = await client.start_medical_stream_transcription(
                language_code="en-US",
                media_sample_rate_hz=16000,
                media_encoding="pcm",
                specialty="PRIMARYCARE",  # Options: PRIMARYCARE, CARDIOLOGY, NEUROLOGY, ONCOLOGY, RADIOLOGY, UROLOGY
                type="DICTATION",  # Options: CONVERSATION, DICTATION
                show_speaker_label=False,  # Enable if you need speaker identification
                enable_channel_identification=False,
                vocabulary_name=None,  # You can create custom medical vocabularies
                content_identification_type="PHI"  # Identifies Protected Health Information
            )

            # Create handler for results
            handler = MedicalTranscriptHandler(result_queue)
            
            # Start processing results
            await asyncio.gather(
                self.write_chunks(stream, local_audio_queue, use_buffer),
                self.handle_results(stream, handler)
            )
            
        except Exception as e:
            print(f"AWS Medical Transcribe error: {e}")
            result_queue.put({"error": f"AWS Medical Transcribe error: {e}"})

    async def write_chunks(self, stream, local_audio_queue, use_buffer):
        """Write audio chunks to the AWS stream"""
        try:
            if use_buffer and rolling_buffer:
                print("Sending buffered audio to AWS")
                for chunk in rolling_buffer:
                    await stream.input_stream.send_audio_event(audio_chunk=chunk)
                    await asyncio.sleep(0.01)

            while not stop_event.is_set():
                try:
                    chunk = await asyncio.get_running_loop().run_in_executor(
                        None, lambda: local_audio_queue.get(timeout=1.0)
                    )
                    
                    if chunk is None:
                        break
                    
                    # Add to rolling buffer
                    rolling_buffer.append(chunk)
                    max_chunks = int((BUFFER_SECONDS * 16000) / max(len(chunk), 1))
                    if len(rolling_buffer) > max_chunks:
                        rolling_buffer.pop(0)
                    
                    await stream.input_stream.send_audio_event(audio_chunk=chunk)
                    await asyncio.sleep(0.01)
                    
                except queue.Empty:
                    await asyncio.sleep(0.1)
                    continue
                except Exception as e:
                    print(f"Error writing audio chunk: {e}")
                    break
                    
            await stream.input_stream.end_stream()
            
        except Exception as e:
            print(f"Write chunks error: {e}")

    async def handle_results(self, stream, handler):
        """Handle transcription results from AWS stream"""
        try:
            async for event in stream.output_stream:
                await handler.handle_transcript_event(event)
        except Exception as e:
            print(f"Results handler error: {e}")

    async def manage_aws_medical_sessions():
        """
        Manage AWS Medical Transcribe sessions with rollover capability.
        """
        session_id = 1
        while not stop_event.is_set():
            local_queue = queue.Queue()
            
            print(f"Starting AWS medical session {session_id}")
            
            # Create transcribe streaming client
            try:
                client = TranscribeStreamingClient(region="us-east-1")
                
                # Start medical stream transcription
                stream = await client.start_medical_stream_transcription(
                    language_code="en-US",
                    media_sample_rate_hz=16000,
                    media_encoding="pcm",
                    specialty="PRIMARYCARE",
                    type="DICTATION",
                    show_speaker_label=False,
                    enable_channel_identification=False,
                    content_identification_type="PHI"
                )

                # Create handler
                handler = MedicalTranscriptHandler(result_queue)
                
                # Run session tasks
                session_start = time.time()
                
                async def write_audio():
                    try:
                        if session_id > 1 and rolling_buffer:
                            for chunk in rolling_buffer[-10:]:  # Send last 10 chunks for continuity
                                await stream.input_stream.send_audio_event(audio_chunk=chunk)
                                await asyncio.sleep(0.01)

                        while time.time() - session_start < SESSION_TTL - BUFFER_SECONDS:
                            try:
                                chunk = await asyncio.get_running_loop().run_in_executor(
                                    None, lambda: audio_queue.get(timeout=1.0)
                                )
                                
                                if chunk is None:
                                    break
                                
                                local_queue.put(chunk)
                                
                                # Add to rolling buffer
                                rolling_buffer.append(chunk)
                                max_chunks = int((BUFFER_SECONDS * 16000) / max(len(chunk), 1))
                                if len(rolling_buffer) > max_chunks:
                                    rolling_buffer.pop(0)
                                
                                await stream.input_stream.send_audio_event(audio_chunk=chunk)
                                await asyncio.sleep(0.01)
                                
                            except queue.Empty:
                                await asyncio.sleep(0.1)
                                continue
                            except Exception as e:
                                print(f"Audio write error: {e}")
                                break
                                
                        await stream.input_stream.end_stream()
                        
                    except Exception as e:
                        print(f"Write audio error: {e}")

                async def read_results():
                    try:
                        async for event in stream.output_stream:
                            await handler.handle_transcript_event(event)
                    except Exception as e:
                        print(f"Read results error: {e}")

                # Run both tasks concurrently
                await asyncio.gather(write_audio(), read_results())
                
            except Exception as e:
                print(f"AWS session error: {e}")
                result_queue.put({"error": f"AWS session error: {e}"})
                await asyncio.sleep(5)  # Wait before retry
                
            # Session rollover
            if not stop_event.is_set():
                print(f"Rolling over AWS medical session {session_id} -> {session_id + 1}")
                session_id += 1
                await asyncio.sleep(1)  # Brief pause between sessions
            else:
                break

    async def send_aws_results_to_ws():
        """
        Forward AWS medical transcription results to WebSocket client.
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
                print("Forwarding AWS medical error to client:", item["error"])
                try:
                    await ws.send_text(json.dumps({
                        "type": "error", 
                        "message": item["error"],
                        "service": "aws_medical"
                    }))
                except Exception as e:
                    print("Failed sending error:", e)
                    break
            else:
                try:
                    print("Forwarding AWS medical transcript to client:", item.get("transcript", ""))
                    await ws.send_text(json.dumps({"type": "transcript", **item}))
                except Exception as e:
                    print("Failed sending transcript:", e)
                    break

    # Start background tasks
    send_task = asyncio.create_task(send_aws_results_to_ws())
    session_task = asyncio.create_task(manage_aws_medical_sessions())

    # Main receive loop: accept audio bytes, push to audio_queue
    try:
        while True:
            try:
                data = await ws.receive_bytes()
                print(f"Received medical audio chunk: {len(data)} bytes")
                
                if data == b"__END__":
                    print("Received END signal, closing AWS medical session")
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
            
        print("AWS Medical STT connection closed")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "service": "AWS Medical Speech-to-Text",
        "specialty": "PRIMARYCARE",
        "type": "DICTATION"
    }


@app.get("/specialties")
async def available_specialties():
    """Return available AWS Medical Transcribe specialties"""
    return {
        "available_specialties": [
            {
                "name": "PRIMARYCARE",
                "description": "Primary care and general medicine"
            },
            {
                "name": "CARDIOLOGY", 
                "description": "Cardiovascular and heart-related medical terms"
            },
            {
                "name": "NEUROLOGY",
                "description": "Neurological and brain-related medical terms"
            },
            {
                "name": "ONCOLOGY",
                "description": "Cancer and oncology-related medical terms"
            },
            {
                "name": "RADIOLOGY",
                "description": "Radiology and imaging-related medical terms"
            },
            {
                "name": "UROLOGY",
                "description": "Urology and kidney-related medical terms"
            }
        ],
        "available_types": [
            {
                "name": "CONVERSATION",
                "description": "Multi-speaker conversations (doctor-patient)"
            },
            {
                "name": "DICTATION", 
                "description": "Single speaker dictation (clinical notes)"
            }
        ],
        "current_config": {
            "specialty": "PRIMARYCARE",
            "type": "DICTATION"
        }
    }


# Alternative implementation using boto3 directly (simpler but less streaming-optimized)
@app.websocket("/aws-medical-stt-simple")
async def aws_medical_simple_endpoint(ws: WebSocket):
    """
    Simplified AWS Medical Transcribe endpoint using batch processing.
    Good for shorter audio segments.
    """
    await ws.accept()
    print("AWS Medical STT (Simple) connection established")
    
    # Initialize boto3 client
    transcribe = boto3.client('transcribe', region_name='us-east-1')
    
    audio_buffer = bytearray()
    chunk_duration = 5  # Process every 5 seconds
    sample_rate = 16000
    chunk_size = sample_rate * chunk_duration * 2  # 2 bytes per sample (int16)
    
    try:
        while True:
            try:
                data = await ws.receive_bytes()
                
                if data == b"__END__":
                    # Process final buffer
                    if len(audio_buffer) > 0:
                        await process_audio_chunk(audio_buffer, transcribe, ws)
                    break
                    
                audio_buffer.extend(data)
                
                # Process when buffer reaches chunk size
                if len(audio_buffer) >= chunk_size:
                    chunk_to_process = bytes(audio_buffer[:chunk_size])
                    audio_buffer = audio_buffer[chunk_size:]
                    
                    # Process chunk in background
                    asyncio.create_task(process_audio_chunk(chunk_to_process, transcribe, ws))
                
            except WebSocketDisconnect:
                print("WebSocket disconnected")
                break
            except Exception as e:
                print(f"WebSocket error: {e}")
                break
                
    except Exception as e:
        print(f"Main loop error: {e}")
    finally:
        print("AWS Medical STT (Simple) connection closed")


async def process_audio_chunk(audio_data, transcribe_client, websocket):
    """
    Process audio chunk using AWS Transcribe Medical (batch mode).
    """
    try:
        # Create temporary job name
        job_name = f"medical-job-{int(time.time() * 1000)}"
        
        # For real implementation, you'd upload to S3 first
        # This is a simplified example showing the API structure
        
        # Note: AWS Transcribe Medical batch API requires S3 upload
        # For true streaming, use the streaming client shown above
        
        result_data = {
            "transcript": "[Batch processing - implement S3 upload for full functionality]",
            "is_final": True,
            "confidence": 0.0,
            "words": [],
            "model": "medical_batch",
            "service": "aws_transcribe_medical_batch"
        }
        
        await websocket.send_text(json.dumps({"type": "transcript", **result_data}))
        
    except Exception as e:
        print(f"Batch processing error: {e}")
        await websocket.send_text(json.dumps({
            "type": "error", 
            "message": f"Batch processing error: {e}",
            "service": "aws_medical_batch"
        }))


if __name__ == "__main__":
    print("Starting AWS Medical Speech-to-Text FastAPI server...")
    print("Required dependencies:")
    print("  pip install amazon-transcribe boto3 fastapi uvicorn websockets")
    print("")
    print("Available endpoints:")
    print("  - WebSocket (Streaming): ws://localhost:8000/aws-medical-stt")
    print("  - WebSocket (Simple): ws://localhost:8000/aws-medical-stt-simple")
    print("  - Health: http://localhost:8000/health")
    print("  - Specialties: http://localhost:8000/specialties")
    print("")
    print("Make sure to configure AWS credentials before running!")
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )