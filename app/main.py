"""API REST (FastAPI). Lance avec : uvicorn app.main:app --reload"""
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app import multi_agent
from app.db import list_analyses, save_analysis
from app.parsers import extract_text

app = FastAPI(title="CareerPilot AI")


class StartRequest(BaseModel):
    cv_text: str


class ReviewRequest(BaseModel):
    thread_id: str
    decision: str  # "accept" ou "reject"
    feedback: str = ""


@app.post("/upload-cv")
async def upload_cv(file: UploadFile = File(...)):
    try:
        return {"cv_text": extract_text(file.filename, await file.read())}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/start")
def start(req: StartRequest):
    if len(req.cv_text.strip()) < 50:
        raise HTTPException(400, "CV trop court ou illisible.")
    thread_id = str(uuid.uuid4())
    return {"thread_id": thread_id, **multi_agent.start(req.cv_text, thread_id)}


@app.post("/review")
def review(req: ReviewRequest):
    out = multi_agent.resume(req.decision, req.feedback, req.thread_id)
    if out["status"] == "done" and out["decision"] == "accept":
        save_analysis(out["final"])
    return {"thread_id": req.thread_id, **out}


@app.get("/history")
def history():
    return list_analyses()
