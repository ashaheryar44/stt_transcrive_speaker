## Microphone Speech-to-Text

This project records microphone audio in small chunks and transcribes each chunk
with the OpenAI speech-to-text API. Transcripts print to the console and can
optionally be appended to a text file.

### 1. Install dependencies

Use the existing `venv` in this repo if you already have it activated, or create
one with Python 3.11/3.12:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you see PortAudio errors on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y libportaudio2 portaudio19-dev
```

### 2. Run speech-to-text

Start listening and transcribing in the console (requires `OPENAI_API_KEY`):

```bash
export OPENAI_API_KEY="your-key"
python main.py
```

Useful options:

```bash
python main.py --model small --chunk-duration 3
python main.py --output-file transcript.txt
python main.py --list-devices
python main.py --normalize --target-rms 0.12
python main.py --overlap 0.5 --carry-prompt
python main.py --api-model gpt-4o-mini-transcribe
```

Stop with **Ctrl+C**.

### Notes

- API usage requires network access and will incur usage costs.
- Transcription language is fixed to English in the code.
- For better quality, enable `--carry-prompt` or increase `--chunk-duration`.
- For better speed, lower `--chunk-duration` or reduce `--overlap`.
