import asyncio
import websockets
import soundfile as sf
import numpy as np
import librosa
import json
import os

AUDIO_PATH = "/home/shikhin/SETHU_AI/Speech-Streaming-STT-Benchmarking/Communication Skills_ A Patient-Centered Approach.wav"
WS_URI = "ws://localhost:8000/medical-stt"  # Updated endpoint
OUTPUT_JSON = "medical_final_transcripts.json"

def prepare_audio(path, target_sr=16000):
    """
    Load and prepare audio for medical STT processing.
    """
    print(f"Loading audio from: {path}")
    data, sr = sf.read(path, dtype="float32")
    
    # Convert to mono if stereo
    if data.ndim > 1:
        data = np.mean(data, axis=1)
        print(f"Converted stereo to mono")
    
    # Resample if needed
    if sr != target_sr:
        print(f"Resampling from {sr}Hz to {target_sr}Hz")
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    
    # Convert to 16-bit PCM
    int16 = (data * 32767.0).clip(-32768, 32767).astype(np.int16)
    
    duration = len(int16) / sr
    print(f"Audio prepared: {duration:.2f} seconds, {sr}Hz, {len(int16)} samples")
    
    return int16, sr

async def stream_medical_audio():
    """
    Stream audio to medical STT server and collect final transcripts.
    """
    if not os.path.exists(AUDIO_PATH):
        print(f"❌ Audio file not found: {AUDIO_PATH}")
        return
    
    audio, sr = prepare_audio(AUDIO_PATH, target_sr=16000)
    chunk_dur = 0.2  # 200ms chunks
    chunk_size = int(sr * chunk_dur)

    final_transcripts = []
    interim_transcripts = []

    try:
        print(f"Connecting to medical STT server: {WS_URI}")
        async with websockets.connect(WS_URI, max_size=None) as ws:
            print("✅ Connected to medical STT server")
            
            async def recv_medical_msgs():
                """Receive and process medical transcription results."""
                try:
                    while True:
                        msg = await ws.recv()
                        print("Medical STT Server Response:", msg)
                        
                        try:
                            parsed = json.loads(msg)
                            
                            if parsed.get("type") == "error":
                                print(f"❌ Server error: {parsed.get('message', 'Unknown error')}")
                                continue
                            
                            if parsed.get("type") == "transcript":
                                transcript_data = {
                                    "transcript": parsed.get("transcript", ""),
                                    "confidence": parsed.get("confidence", 0.0),
                                    "is_final": parsed.get("is_final", False),
                                    "words": parsed.get("words", []),
                                    "model": parsed.get("model", "medical_dictation")
                                }
                                
                                if parsed.get("is_final", False):
                                    print(f"📝 Final: {transcript_data['transcript']} (conf: {transcript_data['confidence']:.2f})")
                                    final_transcripts.append(transcript_data)
                                else:
                                    print(f"⏳ Interim: {transcript_data['transcript']}")
                                    interim_transcripts.append(transcript_data)
                                    
                        except json.JSONDecodeError as e:
                            print(f"❌ JSON decode error: {e}")
                            
                except websockets.exceptions.ConnectionClosed:
                    print("📡 WebSocket connection closed by server")
                except Exception as e:
                    print(f"❌ Receive error: {e}")

            # Start receiving task
            recv_task = asyncio.create_task(recv_medical_msgs())

            # Stream audio in chunks
            num_frames = len(audio)
            total_chunks = (num_frames + chunk_size - 1) // chunk_size
            
            print(f"🎵 Streaming {total_chunks} audio chunks ({chunk_dur}s each)")
            
            for i, start in enumerate(range(0, num_frames, chunk_size)):
                end = min(start + chunk_size, num_frames)
                chunk = audio[start:end]
                
                # Send chunk to medical STT server
                await ws.send(chunk.tobytes())
                
                # Progress indicator
                if (i + 1) % 10 == 0 or i == total_chunks - 1:
                    progress = (i + 1) / total_chunks * 100
                    print(f"📊 Progress: {progress:.1f}% ({i + 1}/{total_chunks} chunks)")
                
                # Real-time playback delay
                await asyncio.sleep((end - start) / sr)

            # Signal end of audio
            print("🏁 Sending END signal")
            await ws.send(b"__END__")

            # Wait for final results
            print("⏰ Waiting for final medical transcription results...")
            await asyncio.sleep(3.0)
            recv_task.cancel()

    except websockets.exceptions.InvalidStatusCode as e:
        print(f"❌ WebSocket connection failed: {e}")
        print("   Make sure the medical STT server is running on localhost:8000")
        return
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return

    # Save medical transcription results
    output_data = {
        "audio_file": AUDIO_PATH,
        "model": "medical_dictation",
        "total_final_transcripts": len(final_transcripts),
        "total_interim_transcripts": len(interim_transcripts),
        "final_transcripts": final_transcripts,
        "processing_summary": {
            "audio_duration_seconds": len(audio) / sr,
            "chunks_sent": total_chunks,
            "chunk_duration_ms": chunk_dur * 1000
        }
    }
    
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Medical transcription results saved to {OUTPUT_JSON}")
    print(f"📊 Summary:")
    print(f"   - Final transcripts: {len(final_transcripts)}")
    print(f"   - Interim transcripts: {len(interim_transcripts)}")
    print(f"   - Audio duration: {len(audio) / sr:.2f} seconds")
    
    # Print final transcript text
    if final_transcripts:
        print(f"\n📄 Complete Medical Transcript:")
        print("-" * 50)
        full_transcript = " ".join([t["transcript"] for t in final_transcripts])
        print(full_transcript)
        print("-" * 50)


if __name__ == "__main__":
    print("🏥 Starting Medical STT Audio Client")
    asyncio.run(stream_medical_audio())