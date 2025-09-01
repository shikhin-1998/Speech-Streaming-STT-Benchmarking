# server.py
import asyncio
import websockets

async def handler(websocket):
    print("Client connected")
    try:
        async for message in websocket:
            print(f"Received chunk of size {len(message)} bytes")
            # TODO: Process with STT here (Whisper, Google, NeMo, etc.)
    except websockets.ConnectionClosed:
        print("Connection closed")

async def main():
    async with websockets.serve(handler, "localhost", 8765):
        print("WebSocket server running on ws://localhost:8765")
        await asyncio.Future()  # run forever

if __name__ == "__main__":
    asyncio.run(main())
