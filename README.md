# Meeting Intelligence — Local MVP
## Overview
This project accepts meeting audio/video, transcribes, performs
simple diarization, builds embeddings and FAISS index, and
summarizes the meeting. It runs locally with a small footprint.

## Prereqs
- Python 3.10+
- ffmpeg installed & in PATH
- Optional: OpenAI API key for faster transcription & better
summarization (set OPENAI_API_KEY env var)
- Optional: whisper.cpp binary (set WHISPER_CPP_BIN env var)
## Setup (run these commands)
# from project root where README is
cd backend
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
# start the backend
export OPENAI_API_KEY="YOUR_KEY" # optional
uvicorn app.main:app --reload --port 8000
# open frontend in browser:
# if backend runs on same host, open file frontend/index.html in
browser (or serve via simple http)
python3 -m http.server --directory frontend 3000
# then open http://localhost:3000
## How it works (summary)
1. Upload audio via frontend -> POST /api/upload
2. Background job transcribes using whisper.cpp or OpenAI
3. Simple silence-based diarization + text mapping
4. Chunking -> sentence-transformers embeddings -> FAISS index
5. Summarization via OpenAI (if available) or local T5-small
6. Results saved in SQLite and available via /api/meetings/{id}
7. Semantic search via /api/search
## Files
- backend/app: FastAPI backend, pipeline, DB models
- frontend/index.html: simple UI (drop-in)
## Notes & improvements
- For better diarization, integrate pyannote.audio (requires GPU
or Hugging Face auth).
- For production, move uploads to S3, DB to Postgres, vectorstore
to managed service.
- For very long meetings, use map-reduce summarization (already
approximated in code).