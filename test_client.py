#!/usr/bin/env python3
"""
Test client for the Google STT WebSocket server
This script demonstrates how to connect and send audio data to the server
"""

import asyncio
import websockets
import json
import wave
import sys
import os

async def test_websocket_client(audio_file_path=None):
    """Test the WebSocket STT server"""
    
    uri = "ws://localhost:8765"
    
    try:
        async with websockets.connect(uri) as websocket:
            print(f"Connected to {uri}")
            
            if audio_file_path and os.path.exists(audio_file_path):
                # Send audio file in chunks
                await send_audio_file(websocket, audio_file_path)
            else:
                # Send a simple test message
                print("No audio file provided, sending test message...")
                await websocket.send(b"test audio data")
            
            # Listen for responses
            print("Listening for STT responses...")
            async for message in websocket:
                try:
                    data = json.loads(message)
                    if data['type'] == 'transcript':
                        print(f"Transcript: {data['transcript']}")
                        print(f"Final: {data['is_final']}")
                        print(f"Confidence: {data['confidence']}")
                        print("-" * 50)
                    elif data['type'] == 'error':
                        print(f"Error: {data['message']}")
                except json.JSONDecodeError:
                    print(f"Received non-JSON message: {message}")
                    
    except websockets.exceptions.ConnectionRefused:
        print("Connection refused. Make sure the server is running on localhost:8765")
    except Exception as e:
        print(f"Error: {e}")

async def send_audio_file(websocket, audio_file_path):
    """Send audio file in chunks to the WebSocket server"""
    
    try:
        with wave.open(audio_file_path, 'rb') as audio_file:
            # Check audio format
            channels = audio_file.getnchannels()
            sample_width = audio_file.getsampwidth()
            frame_rate = audio_file.getframerate()
            
            print(f"Audio file info:")
            print(f"  Channels: {channels}")
            print(f"  Sample width: {sample_width} bytes")
            print(f"  Frame rate: {frame_rate} Hz")
            
            # Read and send audio in chunks
            chunk_size = 4096  # 4KB chunks
            total_chunks = 0
            
            while True:
                audio_chunk = audio_file.readframes(chunk_size)
                if not audio_chunk:
                    break
                
                await websocket.send(audio_chunk)
                total_chunks += 1
                
                # Small delay to simulate real-time streaming
                await asyncio.sleep(0.1)
            
            print(f"Sent {total_chunks} audio chunks")
            
    except Exception as e:
        print(f"Error reading audio file: {e}")

def create_test_audio():
    """Create a simple test audio file for testing"""
    import numpy as np
    
    # Create a simple sine wave (440 Hz for 2 seconds)
    sample_rate = 16000
    duration = 2.0
    frequency = 440.0
    
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio_data = np.sin(2 * np.pi * frequency * t)
    
    # Convert to 16-bit PCM
    audio_data = (audio_data * 32767).astype(np.int16)
    
    # Save as WAV file
    with wave.open('test_audio.wav', 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_data.tobytes())
    
    print("Created test_audio.wav for testing")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        print(f"Testing with audio file: {audio_file}")
        asyncio.run(test_websocket_client(audio_file))
    else:
        print("No audio file provided. Creating test audio file...")
        create_test_audio()
        print("Run the server first, then run this script again with: python test_client.py test_audio.wav")
