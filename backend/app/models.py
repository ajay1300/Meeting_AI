from sqlalchemy import Column, Integer, String, Text, DateTime, JSON
from sqlalchemy.sql import func
from .db import Base


class Meeting(Base):
    __tablename__ = "meetings"
    id = Column(String, primary_key=True, index=True)
    filename = Column(String)
    status = Column(String, default="queued")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Transcript(Base):
    __tablename__ = "transcripts"
    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(String, index=True)
    speaker = Column(String)
    start_sec = Column(Integer)
    end_sec = Column(Integer)
    text = Column(Text)


class Summary(Base):
    __tablename__ = "summaries"
    meeting_id = Column(String, primary_key=True)
    summary_text = Column(Text)
    decisions = Column(JSON, nullable=True)  # list
    action_items = Column(JSON, nullable=True)  # list
    sentiment = Column(String, nullable=True)


class Job(Base):
    __tablename__ = "jobs"
    id = Column(String, primary_key=True, index=True)
    meeting_id = Column(String, index=True)
    status = Column(String, default="queued")
    logs = Column(Text, nullable=True)
