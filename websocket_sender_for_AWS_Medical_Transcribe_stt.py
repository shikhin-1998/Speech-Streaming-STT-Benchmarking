import asyncio
import websockets
import soundfile as sf
import numpy as np
import librosa
import json
import os

AUDIO_PATH = "/home/shikhin/SETHU_AI/Speech-Streaming-STT-Benchmarking/Communication Skills_ A Patient-Centered Approach.wav"
WS_URI = "ws://localhost:8000/aws-medical-stt"  # AWS Medical Transcribe endpoint
OUTPUT_JSON = "aws_medical_final_transcripts.json"

def prepare_audio(path, target_sr=16000):
    """
    Load and prepare audio for AWS Medical Transcribe processing.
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
    
    # Convert to 16-bit PCM (AWS Medical Transcribe requirement)
    int16 = (data * 32767.0).clip(-32768, 32767).astype(np.int16)
    
    duration = len(int16) / sr
    print(f"Audio prepared: {duration:.2f} seconds, {sr}Hz, {len(int16)} samples")
    
    return int16, sr

async def stream_aws_medical_audio():
    """
    Stream audio to AWS Medical Transcribe server and collect medical transcripts.
    """
    if not os.path.exists(AUDIO_PATH):
        print(f"❌ Audio file not found: {AUDIO_PATH}")
        return
    
    audio, sr = prepare_audio(AUDIO_PATH, target_sr=16000)
    chunk_dur = 0.2  # 200ms chunks (optimal for AWS streaming)
    chunk_size = int(sr * chunk_dur)

    final_transcripts = []
    interim_transcripts = []
    phi_detected = []  # Track Protected Health Information

    try:
        print(f"Connecting to AWS Medical STT server: {WS_URI}")
        async with websockets.connect(WS_URI, max_size=None) as ws:
            print("✅ Connected to AWS Medical STT server")
            
            async def recv_aws_medical_msgs():
                """Receive and process AWS Medical Transcribe results."""
                try:
                    while True:
                        msg = await ws.recv()
                        print("AWS Medical STT Server Response:", msg)
                        
                        try:
                            parsed = json.loads(msg)
                            
                            if parsed.get("type") == "error":
                                print(f"❌ AWS Medical Server error: {parsed.get('message', 'Unknown error')}")
                                continue
                            
                            if parsed.get("type") == "transcript":
                                transcript_data = {
                                    "transcript": parsed.get("transcript", ""),
                                    "confidence": parsed.get("confidence", 0.0),
                                    "is_final": parsed.get("is_final", False),
                                    "words": parsed.get("words", []),
                                    "model": parsed.get("model", "aws_medical"),
                                    "service": parsed.get("service", "aws_transcribe_medical"),
                                    "specialty": parsed.get("specialty", "PRIMARYCARE"),
                                    "phi_detected": parsed.get("phi_detected", False),
                                    "timestamp": parsed.get("timestamp", "")
                                }
                                
                                if parsed.get("is_final", False):
                                    print(f"🏥 Final Medical: {transcript_data['transcript']} (conf: {transcript_data['confidence']:.2f})")
                                    if transcript_data.get("phi_detected", False):
                                        print(f"🔒 PHI Detected in transcript")
                                        phi_detected.append(transcript_data)
                                    final_transcripts.append(transcript_data)
                                else:
                                    print(f"⏳ Interim Medical: {transcript_data['transcript']}")
                                    interim_transcripts.append(transcript_data)
                                    
                        except json.JSONDecodeError as e:
                            print(f"❌ JSON decode error: {e}")
                            
                except websockets.exceptions.ConnectionClosed:
                    print("📡 AWS Medical WebSocket connection closed by server")
                except Exception as e:
                    print(f"❌ AWS Medical receive error: {e}")

            # Start receiving task
            recv_task = asyncio.create_task(recv_aws_medical_msgs())

            # Stream audio in chunks
            num_frames = len(audio)
            total_chunks = (num_frames + chunk_size - 1) // chunk_size
            
            print(f"🎵 Streaming {total_chunks} medical audio chunks ({chunk_dur}s each)")
            
            for i, start in enumerate(range(0, num_frames, chunk_size)):
                end = min(start + chunk_size, num_frames)
                chunk = audio[start:end]
                
                # Send chunk to AWS Medical STT server
                await ws.send(chunk.tobytes())
                
                # Progress indicator with medical context
                if (i + 1) % 25 == 0 or i == total_chunks - 1:
                    progress = (i + 1) / total_chunks * 100
                    elapsed_time = (end / sr)
                    print(f"🏥 Medical STT Progress: {progress:.1f}% ({i + 1}/{total_chunks} chunks, {elapsed_time:.1f}s)")
                
                # Real-time playback delay for natural streaming
                await asyncio.sleep((end - start) / sr)

            # Signal end of medical audio
            print("🏁 Sending END signal to AWS Medical STT")
            await ws.send(b"__END__")

            # Wait for final medical results
            print("⏰ Waiting for final AWS Medical transcription results...")
            await asyncio.sleep(5.0)  # Extra time for medical processing
            recv_task.cancel()

    except websockets.exceptions.InvalidStatusCode as e:
        print(f"❌ AWS Medical WebSocket connection failed: {e}")
        print("   Make sure the AWS Medical STT server is running on localhost:8000")
        print("   And check your AWS credentials are configured correctly")
        return
    except Exception as e:
        print(f"❌ AWS Medical connection error: {e}")
        return

    # Save AWS Medical transcription results
    output_data = {
        "audio_file": AUDIO_PATH,
        "service": "aws_transcribe_medical",
        "model": "medical_dictation",
        "specialty": "PRIMARYCARE",
        "total_final_transcripts": len(final_transcripts),
        "total_interim_transcripts": len(interim_transcripts),
        "phi_detected_count": len(phi_detected),
        "final_transcripts": final_transcripts,
        "interim_transcripts": interim_transcripts[-50:],  # Keep last 50 interim for analysis
        "phi_detections": phi_detected,
        "processing_summary": {
            "audio_duration_seconds": len(audio) / sr,
            "chunks_sent": total_chunks,
            "chunk_duration_ms": chunk_dur * 1000,
            "total_words": sum(len(t.get("words", [])) for t in final_transcripts),
            "average_confidence": np.mean([t.get("confidence", 0) for t in final_transcripts]) if final_transcripts else 0
        },
        "medical_stats": {
            "medical_terms_detected": count_medical_terms(final_transcripts),
            "phi_categories": categorize_phi(phi_detected),
            "transcript_quality": assess_medical_quality(final_transcripts)
        }
    }
    
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n✅ AWS Medical transcription results saved to {OUTPUT_JSON}")
    print(f"🏥 Medical Summary:")
    print(f"   - Final transcripts: {len(final_transcripts)}")
    print(f"   - Interim transcripts: {len(interim_transcripts)}")
    print(f"   - PHI detections: {len(phi_detected)}")
    print(f"   - Audio duration: {len(audio) / sr:.2f} seconds")
    print(f"   - Average confidence: {output_data['processing_summary']['average_confidence']:.2f}")
    
    # Print complete medical transcript
    if final_transcripts:
        print(f"\n📋 Complete Medical Transcript:")
        print("=" * 60)
        full_transcript = " ".join([t["transcript"] for t in final_transcripts])
        print(full_transcript)
        print("=" * 60)
        
        # Highlight any PHI detected
        if phi_detected:
            print(f"\n🔒 Protected Health Information Detected:")
            for phi in phi_detected:
                print(f"   - {phi['transcript']} (confidence: {phi['confidence']:.2f})")


def count_medical_terms(transcripts):
    """
    Count medical terminology in transcripts for quality assessment.
    """
    medical_keywords = [
        "patient", "diagnosis", "treatment", "medication", "symptoms",
        "doctor", "nurse", "clinic", "hospital", "therapy",
        "hypertension", "diabetes", "cardiovascular", "respiratory",
        "mg", "ml", "mcg", "units", "dosage", "prescription",
        "blood pressure", "heart rate", "temperature", "vital signs"
    ]
    
    total_count = 0
    full_text = " ".join([t.get("transcript", "").lower() for t in transcripts])
    
    for term in medical_keywords:
        count = full_text.count(term.lower())
        if count > 0:
            total_count += count
            
    return total_count


def categorize_phi(phi_detections):
    """
    Categorize types of Protected Health Information detected.
    """
    categories = {
        "names": 0,
        "dates": 0,
        "addresses": 0,
        "phone_numbers": 0,
        "other": 0
    }
    
    # This is a simplified categorization - AWS provides more detailed PHI types
    for phi in phi_detections:
        transcript = phi.get("transcript", "").lower()
        if any(word in transcript for word in ["name", "called", "patient"]):
            categories["names"] += 1
        elif any(word in transcript for word in ["date", "born", "birth"]):
            categories["dates"] += 1
        elif any(word in transcript for word in ["address", "street", "avenue"]):
            categories["addresses"] += 1
        elif any(word in transcript for word in ["phone", "number", "call"]):
            categories["phone_numbers"] += 1
        else:
            categories["other"] += 1
            
    return categories


def assess_medical_quality(transcripts):
    """
    Assess the quality of medical transcription.
    """
    if not transcripts:
        return {"score": 0, "assessment": "No transcripts"}
    
    total_confidence = sum(t.get("confidence", 0) for t in transcripts)
    avg_confidence = total_confidence / len(transcripts)
    
    total_words = sum(len(t.get("words", [])) for t in transcripts)
    
    if avg_confidence >= 0.9:
        quality = "Excellent"
    elif avg_confidence >= 0.8:
        quality = "Good"
    elif avg_confidence >= 0.7:
        quality = "Fair"
    else:
        quality = "Poor"
    
    return {
        "score": avg_confidence,
        "assessment": quality,
        "total_words": total_words,
        "recommendation": "Review low-confidence segments" if avg_confidence < 0.8 else "Transcription quality is good"
    }


# Alternative function for testing different AWS Medical configurations
async def test_medical_specialties():
    """
    Test different medical specialties by connecting to different endpoints.
    """
    specialties = [
        ("PRIMARYCARE", "ws://localhost:8000/aws-medical-stt"),
        ("CARDIOLOGY", "ws://localhost:8000/aws-medical-stt-cardiology"),
        ("NEUROLOGY", "ws://localhost:8000/aws-medical-stt-neurology")
    ]
    
    print("🧪 Testing different AWS Medical specialties...")
    
    for specialty, uri in specialties:
        print(f"\n🏥 Testing {specialty} specialty...")
        try:
            async with websockets.connect(uri, max_size=None) as ws:
                # Send a small test chunk
                test_audio = np.zeros(1600, dtype=np.int16)  # 100ms of silence
                await ws.send(test_audio.tobytes())
                await ws.send(b"__END__")
                
                # Wait for response
                try:
                    response = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    print(f"✅ {specialty} specialty available")
                except asyncio.TimeoutError:
                    print(f"⏰ {specialty} specialty timeout")
                    
        except Exception as e:
            print(f"❌ {specialty} specialty not available: {e}")


if __name__ == "__main__":
    import sys
    
    print("🏥 AWS Medical Transcribe Audio Client")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "test":
            print("Running specialty tests...")
            asyncio.run(test_medical_specialties())
        else:
            AUDIO_PATH = sys.argv[1]
            print(f"Using custom audio path: {AUDIO_PATH}")
            asyncio.run(stream_aws_medical_audio())
    else:
        print("Starting main AWS Medical STT processing...")
        asyncio.run(stream_aws_medical_audio())