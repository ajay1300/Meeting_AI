from fastapi import APIRouter, File, UploadFile, BackgroundTasks, HTTPException
import os
from .utils import save_upload_file, make_id
from .db import SessionLocal, init_db
from .models import Meeting, Job, Transcript, Summary
from .ai_pipeline import process_meeting_audio

router = APIRouter()

init_db()

UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "./uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    contents = await file.read()
    meeting_id = make_id("m")
    filename = f"{meeting_id}_{file.filename}"
    saved_path = save_upload_file(contents, filename)

    # create DB records
    db = SessionLocal()
    job_id = make_id("j")
    db.add(Meeting(id=meeting_id, filename=filename, status="queued"))
    db.add(Job(id=job_id, meeting_id=meeting_id, status="queued", logs="uploaded"))
    db.commit()
    db.close()

    # spawn background processing
    background_tasks.add_task(_bg_process, meeting_id, saved_path, job_id)
    return {"meeting_id": meeting_id, "job_id": job_id, "status": "queued"}


def _bg_process(meeting_id: str, file_path: str, job_id: str):
    """
    Runs processing and writes results to DB
    """
    db = SessionLocal()
    job = db.query(Job).filter(Job.id == job_id).first()
    try:
        job.status = "processing"
        db.commit()

        result = process_meeting_audio(meeting_id, file_path, db_session=db)

        # Save transcripts: wipe old then insert
        db.query(Transcript).filter(Transcript.meeting_id == meeting_id).delete()
        for s in result["speakered"]:
            t = Transcript(
                meeting_id=meeting_id,
                speaker=s["speaker"],
                start_sec=s["start_sec"],
                end_sec=s["end_sec"],
                text=s["text"],
            )
            db.add(t)

        # Save summary
        summ = result["summary"]
        summary_text = summ.get("summary") if isinstance(summ, dict) else str(summ)
        decisions = summ.get("decisions") if isinstance(summ, dict) else []
        actions = summ.get("action_items") if isinstance(summ, dict) else []

        db.merge(
            Summary(
                meeting_id=meeting_id,
                summary_text=summary_text,
                decisions=decisions,
                action_items=actions,
                sentiment=None,
            )
        )

        # update meeting
        m = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        m.status = "done"
        job.status = "done"
        job.logs = "completed"
        db.commit()
    except Exception as e:
        job.status = "failed"
        job.logs = str(e)
        m = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if m:
            m.status = "failed"
        db.commit()
    finally:
        db.close()
