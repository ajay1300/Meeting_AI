"""
AI Pipeline with working syntax and stable function signatures.
"""

import os
import subprocess
import json
from pathlib import Path
from typing import List, Dict
from pydub import AudioSegment, silence
import numpy as np
faiss = None  # will lazy import
import openai
import tempfile

# Config
WHISPER_CPP_BIN = os.environ.get("WHISPER_CPP_BIN", None)
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "models/ggml-base.bin")

OPENAI_KEY = os.environ.get("OPENAI_API_KEY", None)
if OPENAI_KEY:
    openai.api_key = OPENAI_KEY

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_MODEL = None  # lazy init
T5_SUMMARIZER = None

FAISS_INDEX_DIR = os.environ.get("FAISS_DIR", "./faiss_index")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)


# ---------------- Transcription ----------------
def transcribe_with_whisper_cpp(audio_path: str, output_json: str):
    if not WHISPER_CPP_BIN or not Path(WHISPER_CPP_BIN).exists():
        raise FileNotFoundError("whisper.cpp binary not configured or not found.")
    cmd = [WHISPER_CPP_BIN, "-m", WHISPER_MODEL, "-f", audio_path, "--json", "-otxt"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"whisper.cpp failed: {proc.stderr}")
    with open(output_json, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
    return [{"start": 0.0, "end": None, "text": proc.stdout.strip()}]


def transcribe_with_openai(audio_path: str):
    if not OPENAI_KEY:
        raise RuntimeError("No OPENAI_API_KEY configured for OpenAI transcription.")
    with open(audio_path, "rb") as f:
        resp = openai.Audio.transcriptions.create(file=f, model="whisper-1")
    text = resp.get("text", "")
    return [{"start": 0.0, "end": None, "text": text}]


def transcribe_file(audio_path: str, tmpdir: str):
    out_json = str(Path(tmpdir) / "transcript.json")
    if WHISPER_CPP_BIN and Path(WHISPER_CPP_BIN).exists():
        try:
            return transcribe_with_whisper_cpp(audio_path, out_json)
        except Exception as e:
            print("whisper.cpp failed:", e)
    if OPENAI_KEY:
        return transcribe_with_openai(audio_path)
    raise RuntimeError("No transcription method available. Configure whisper.cpp or OPENAI_API_KEY.")


# ---------------- Diarization (simple) ----------------
def simple_diarize(audio_path: str, min_silence_len=700, silence_thresh=-40):
    audio = AudioSegment.from_file(audio_path)
    silent_ranges = silence.detect_nonsilent(
        audio, min_silence_len=min_silence_len, silence_thresh=silence_thresh
    )
    segments = []
    speaker_toggle = 0
    for start_ms, end_ms in silent_ranges:
        s = int(start_ms / 1000)
        e = int(end_ms / 1000)
        segments.append({
            "start": s,
            "end": e,
            "speaker": f"Speaker_{(speaker_toggle % 2) + 1}",
        })
        speaker_toggle += 1
    if not segments:
        duration = int(len(audio) / 1000)
        return [{"start": 0, "end": duration, "speaker": "Speaker_1"}]
    return segments


# ---------------- Merge segments ----------------
def merge_transcript_and_diarization(trans_segments: List[Dict], diar_segments: List[Dict]):
    full_text = " ".join([s.get("text", "") for s in trans_segments]).strip()
    if not full_text:
        return []

    total_dur = sum((d["end"] - d["start"]) if (d["end"] and d["start"] is not None) else 1 for d in diar_segments)
    if total_dur <= 0:
        parts = len(diar_segments)
        tokens = full_text.split()
        per = max(1, len(tokens) // parts)
        out = []
        idx = 0
        for d in diar_segments:
            seg_text = " ".join(tokens[idx: idx + per])
            idx += per
            out.append({
                "speaker": d["speaker"],
                "start_sec": d["start"],
                "end_sec": d["end"],
                "text": seg_text,
            })
        if idx < len(tokens):
            out[-1]["text"] += " " + " ".join(tokens[idx:])
        return out

    tokens = full_text.split()
    out = []
    token_pointer = 0
    for d in diar_segments:
        dur = (d["end"] - d["start"]) if (d.get("end") and d.get("start") is not None) else 1
        frac = dur / total_dur
        take = max(1, int(len(tokens) * frac))
        seg_text = " ".join(tokens[token_pointer: token_pointer + take])
        token_pointer += take
        out.append({
            "speaker": d["speaker"],
            "start_sec": d["start"],
            "end_sec": d["end"],
            "text": seg_text,
        })
    if token_pointer < len(tokens):
        out[-1]["text"] += " " + " ".join(tokens[token_pointer:])
    return out


# ---------------- Chunking ----------------
def chunk_transcript(speakered_segments: List[Dict], max_words=120):
    chunks = []
    for seg in speakered_segments:
        words = seg["text"].split()
        if len(words) <= max_words:
            chunks.append({
                "text": seg["text"].strip(),
                "speaker": seg["speaker"],
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
            })
            continue
        i = 0
        while i < len(words):
            part = words[i: i + max_words]
            chunks.append({
                "text": " ".join(part).strip(),
                "speaker": seg["speaker"],
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
            })
            i += max_words
    return chunks


# ---------------- Embeddings & FAISS ----------------
def init_embed_model():
    global EMBED_MODEL
    if EMBED_MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not available or incompatible. "
                "Pin huggingface_hub to a compatible version: pip install 'huggingface_hub==0.13.4'"
            ) from e
        EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME)
    return EMBED_MODEL


def embed_texts(texts: List[str]):
    model = init_embed_model()
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return vectors


def build_faiss_index(vectors: np.ndarray, metadatas: List[dict], meeting_id: str):
    global faiss
    if faiss is None:
        try:
            import faiss as _faiss
            faiss = _faiss
        except Exception as e:
            raise ImportError(
                "faiss-cpu failed to import. Tip: ensure numpy<2 or reinstall faiss-cpu."
            ) from e
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors.astype("float32"))
    base = Path(FAISS_INDEX_DIR) / meeting_id
    base.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(base) + ".index")
    with open(str(base) + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False, indent=2)
    return str(base)


def faiss_search(meeting_id: str, query_vec: np.ndarray, k=5):
    global faiss
    if faiss is None:
        try:
            import faiss as _faiss
            faiss = _faiss
        except Exception as e:
            raise ImportError(
                "faiss-cpu failed to import. Tip: ensure numpy<2 or reinstall faiss-cpu."
            ) from e
    base = Path(FAISS_INDEX_DIR) / meeting_id
    idx_path = str(base) + ".index"
    meta_path = str(base) + ".meta.json"
    if not Path(idx_path).exists():
        return []
    index = faiss.read_index(idx_path)
    D, I = index.search(query_vec.astype("float32"), k)
    with open(meta_path, "r", encoding="utf-8") as f:
        metas = json.load(f)
    results = []
    for idx in I[0]:
        if idx < 0 or idx >= len(metas):
            continue
        results.append(metas[idx])
    return results


# ---------------- Summarization ----------------
def summarize_with_openai(text: str):
    if not OPENAI_KEY:
        raise RuntimeError("OpenAI key not configured.")
    prompt = (
        "You are a helpful assistant. Provide a concise meeting summary (3-6 sentences), "
        "a list of action items (task, suggested owner if present), and key decisions. "
        "Return JSON with keys: summary, action_items (list), decisions (list). "
        "If timestamps present, include them. Output only valid JSON.\n\n"
        f"TRANSCRIPT:\n{text}"
    )
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=800,
    )
    out = resp["choices"][0]["message"]["content"]
    try:
        return json.loads(out)
    except Exception:
        return {"summary": out, "action_items": [], "decisions": []}


def summarize_with_t5(text: str):
    global T5_SUMMARIZER
    if T5_SUMMARIZER is None:
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError as e:
            raise ImportError(
                "transformers is required for local summarization. Install with: pip install transformers==4.40.1"
            ) from e
        T5_SUMMARIZER = hf_pipeline("summarization", model="t5-small", truncation=True)
    max_chunk = 500
    text = text.strip()
    if len(text) < max_chunk:
        s = T5_SUMMARIZER(text, max_length=150, min_length=30)[0]["summary_text"]
        return {"summary": s, "action_items": [], "decisions": []}
    parts = [text[i : i + max_chunk] for i in range(0, len(text), max_chunk)]
    summaries = [T5_SUMMARIZER(p, max_length=120, min_length=20)[0]["summary_text"] for p in parts]
    full = " ".join(summaries)
    return {"summary": full, "action_items": [], "decisions": []}


def summarize_text(text: str):
    if OPENAI_KEY:
        try:
            return summarize_with_openai(text)
        except Exception as e:
            print("OpenAI summarization failed:", e)
    return summarize_with_t5(text)


# ---------------- End-to-end orchestrator ----------------
def process_meeting_audio(meeting_id: str, audio_path: str, db_session=None):
    tmpdir = tempfile.mkdtemp(prefix="mproc_")
    try:
        trans_segments = transcribe_file(audio_path, tmpdir)
    except Exception as e:
        raise RuntimeError(f"Transcription failed: {e}")

    diar = simple_diarize(audio_path)
    speakered = merge_transcript_and_diarization(trans_segments, diar)
    chunks = chunk_transcript(speakered, max_words=120)
    texts = [c["text"] for c in chunks]

    vecs = embed_texts(texts)
    metas = []
    for c in enumerate(chunks):
        pass
    metas = []
    for c in chunks:
        metas.append({
            "meeting_id": meeting_id,
            "speaker": c["speaker"],
            "start_sec": c["start_sec"],
            "end_sec": c["end_sec"],
            "text": c["text"],
        })

    build_faiss_index(np.array(vecs), metas, meeting_id)

    chunk_summaries = []
    for t in texts:
        s = summarize_text(t)
        chunk_summaries.append(s.get("summary", "") if isinstance(s, dict) else str(s))
    combined = "\n".join(chunk_summaries)
    final = summarize_text(combined)
    return {"speakered": speakered, "chunks": metas, "summary": final}
