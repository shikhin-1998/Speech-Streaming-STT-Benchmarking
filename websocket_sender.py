# client.py
import asyncio
import websockets
import wave
import time

AUDIO_FILE = "/home/shikhin/SETHU_AI/Speech-Streaming-STT-Benchmarking/Communication Skills_ A Patient-Centered Approach.wav"
CHUNK_SIZE = 1024  # bytes per chunk

async def stream_audio():
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as websocket:
        wf = wave.open(AUDIO_FILE, "rb")

        while True:
            data = wf.readframes(CHUNK_SIZE)
            if not data:
                break
            await websocket.send(data)
            # Sleep so chunks are sent in "real time"
            time.sleep(CHUNK_SIZE / wf.getframerate() / wf.getnchannels() / 2)

        wf.close()
        print("Streaming finished")

if __name__ == "__main__":
    asyncio.run(stream_audio())
