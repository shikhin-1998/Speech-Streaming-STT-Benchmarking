import asyncio
import websockets
import soundfile as sf
import numpy as np
import librosa
import json
import os

AUDIO_PATH = "/home/shikhin/SETHU_AI/Speech-Streaming-STT-Benchmarking/Communication Skills_ A Patient-Centered Approach.wav"
WS_URI = "ws://localhost:8000/ws"
OUTPUT_JSON = "final_transcripts.json"

def prepare_audio(path, target_sr=16000):
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != target_sr:
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    int16 = (data * 32767.0).clip(-32768, 32767).astype(np.int16)
    return int16, sr

async def stream_audio():
    audio, sr = prepare_audio(AUDIO_PATH, target_sr=16000)
    chunk_dur = 0.2
    chunk_size = int(sr * chunk_dur)

    final_transcripts = []

    async with websockets.connect(WS_URI, max_size=None) as ws:
        async def recv_msgs():
            try:
                while True:
                    msg = await ws.recv()
                    print("Server:", msg)
                    try:
                        parsed = json.loads(msg)
                        # only save final sentences
                        if parsed.get("type") == "transcript" and parsed.get("is_final", False):
                            final_transcripts.append({
                                "transcript": parsed.get("transcript", ""),
                                "confidence": parsed.get("confidence", 0.0)
                            })
                    except json.JSONDecodeError:
                        pass
            except Exception:
                pass

        recv_task = asyncio.create_task(recv_msgs())

        num_frames = len(audio)
        for start in range(0, num_frames, chunk_size):
            end = min(start + chunk_size, num_frames)
            chunk = audio[start:end]
            await ws.send(chunk.tobytes())
            await asyncio.sleep((end - start) / sr)

        await ws.send(b"__END__")

        await asyncio.sleep(2.0)
        recv_task.cancel()

    # Save only final transcripts
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_transcripts, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Final transcripts saved to {OUTPUT_JSON}")

if __name__ == "__main__":
    asyncio.run(stream_audio())
