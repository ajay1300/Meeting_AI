from fastapi import APIRouter, HTTPException, Query
from .db import SessionLocal
from .models import Meeting, Transcript, Summary, Job
from .ai_pipeline import init_embed_model, embed_texts, faiss_search

router = APIRouter()


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    db = SessionLocal()
    job = db.query(Job).filter(Job.id == job_id).first()
    db.close()
    if not job:
        raise HTTPException(404, "Job not found")
    return {"job_id": job.id, "meeting_id": job.meeting_id, "status": job.status, "logs": job.logs}


@router.get("/meetings/{meeting_id}")
def get_meeting(meeting_id: str):
    db = SessionLocal()
    m = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not m:
        db.close()
        raise HTTPException(404, "Meeting not found")

    transcripts = (
        db.query(Transcript)
        .filter(Transcript.meeting_id == meeting_id)
        .order_by(Transcript.start_sec)
        .all()
    )
    summ = db.query(Summary).filter(Summary.meeting_id == meeting_id).first()
    db.close()

    tlist = [
        {"speaker": t.speaker, "start_sec": t.start_sec, "end_sec": t.end_sec, "text": t.text}
        for t in transcripts
    ]
    summary = {
        "summary_text": summ.summary_text if summ else None,
        "decisions": summ.decisions if summ else [],
        "action_items": summ.action_items if summ else [],
    }
    return {
        "meeting_id": meeting_id,
        "filename": m.filename,
        "status": m.status,
        "transcript": tlist,
        "summary": summary,
    }


@router.get("/search")
def search(meeting_id: str, q: str = Query(...), k: int = 5):
    """
    Semantic search: returns matching transcript chunks (metadatas) from FAISS for meeting.
    """
    if not q:
        raise HTTPException(400, "query required")

    # embed query
    model = init_embed_model()
    qv = model.encode([q], convert_to_numpy=True)
    results = faiss_search(meeting_id, qv, k=k)
    return {"query": q, "results": results}
