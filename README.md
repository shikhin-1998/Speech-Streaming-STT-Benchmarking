# Speech Streaming STT Benchmarking - Google STT Integration

This project provides a WebSocket server that integrates Google Speech-to-Text for real-time speech recognition.

## Features

- Real-time WebSocket audio streaming
- Google Cloud Speech-to-Text integration
- Streaming recognition with interim results
- Automatic punctuation and word time offsets
- Support for multiple audio formats (LINEAR16, 16kHz)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- `websockets==12.0`
- `google-cloud-speech==2.24.1`
- `google-auth==2.28.1`
- `google-auth-oauthlib==1.2.0`
- `google-auth-httplib2==0.2.0`

### 2. Google Cloud Setup

1. Ensure you have the service account JSON file: `setu-ai-ai-vaid-stt-api-43e863f0a2e0.json`
2. The file should be in the same directory as the server script
3. Enable the Speech-to-Text API in your Google Cloud Console

### 3. Run the Server

```bash
python websocket_receiver_google_stt.py
```

The server will start on `ws://localhost:8765`

## Usage

### WebSocket Connection

Connect to the WebSocket server and send audio chunks as binary data:

```javascript
const ws = new WebSocket('ws://localhost:8765');

ws.onopen = () => {
    console.log('Connected to STT server');
};

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === 'transcript') {
        console.log('Transcript:', data.transcript);
        console.log('Is Final:', data.is_final);
        console.log('Confidence:', data.confidence);
    } else if (data.type === 'error') {
        console.error('Error:', data.message);
    }
};

// Send audio chunks
ws.send(audioChunk);
```

### Audio Format Requirements

- **Encoding**: LINEAR16 (16-bit PCM)
- **Sample Rate**: 16000 Hz
- **Channels**: Mono (1 channel)
- **Language**: English (en-US) - configurable

## Configuration

You can modify the following settings in `websocket_receiver_google_stt.py`:

- **Language**: Change `language_code` in `RecognitionConfig`
- **Sample Rate**: Adjust `sample_rate_hertz` if needed
- **Model**: Use different models like "latest_long" or "latest_short"
- **Features**: Enable/disable automatic punctuation, word time offsets, etc.

## Response Format

The server sends JSON responses with the following structure:

```json
{
    "type": "transcript",
    "transcript": "Hello world",
    "is_final": true,
    "confidence": 0.95
}
```

Or for errors:

```json
{
    "type": "error",
    "message": "Error description"
}
```

## Architecture

The implementation uses:
- **Background Threading**: Google STT processing runs in a separate thread
- **Queue-based Communication**: Audio chunks and results are passed via queues
- **Async WebSocket Handling**: Non-blocking WebSocket communication
- **Streaming Recognition**: Real-time processing with interim results

## Troubleshooting

1. **Authentication Errors**: Ensure the service account JSON file is present and valid
2. **Audio Format Issues**: Verify audio is in LINEAR16 format at 16kHz
3. **Connection Issues**: Check if port 8765 is available
4. **API Quotas**: Monitor Google Cloud Speech-to-Text API usage and quotas

## Performance Notes

- The server processes audio in real-time with minimal latency
- Interim results are provided for better user experience
- Background processing prevents WebSocket blocking
- Memory usage scales with audio chunk size and processing queue
