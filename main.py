import os
import sys
import json
import hashlib
import asyncio
import httpx
import io
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from cachetools import TTLCache
from fastapi.responses import FileResponse, StreamingResponse
from datetime import date
from typing import Optional, Dict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml_engine import FEATURE_COLUMNS, StudentPerformanceEngine

# 1. FastAPI Server aur ML Engine ko chalu krna
app = FastAPI(title="AI 12-Point Student Scorecard Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = StudentPerformanceEngine()

# 2. User se aane wale data ka dhancha (Input Rules)
class StudentAssessmentRequest(BaseModel):
    student_name: str = Field(..., min_length=1)
    roll_no: str = Field(default="N/A")
    course_class: str = Field(default="N/A")
    subject_name: str = Field(default="Overall Aggregate")
    custom_headings: Optional[Dict[str, str]] = Field(default=None)

    # Ghar aur School ka vyavahar (Parent & Teacher Observation)
    home_behavior: str = Field(default="Normal routine at home")
    school_behavior: str = Field(default="Attentive in class")

    # AI API Key (Optional)
    api_key: Optional[str] = Field(default=None)

    # 12 Samasyaon ke numbers
    academic_attendance: float = Field(..., ge=0.0, le=100.0)
    study_habits_hours: float = Field(..., ge=0.0, le=12.0)
    lifestyle_sleep_hours: float = Field(..., ge=3.0, le=12.0)
    environment_support: float = Field(..., ge=1.0, le=10.0)
    learning_clarity: float = Field(..., ge=1.0, le=10.0)
    time_management: float = Field(..., ge=1.0, le=10.0)
    peer_social_index: float = Field(..., ge=1.0, le=10.0)
    physical_health: float = Field(..., ge=1.0, le=10.0)
    digital_focus_score: float = Field(..., ge=1.0, le=10.0)
    subject_confidence: float = Field(..., ge=1.0, le=10.0)
    institutional_alignment: float = Field(..., ge=1.0, le=10.0)
    self_belief_goal: float = Field(..., ge=1.0, le=10.0)

    # 3. AI API (Gemini / OpenAI) ko bhejne ke liye smart prompt banana
def _build_prompt(req, score, grade, ranked_domains):
    domain_lines = "\n".join(
        [f"- {d['en']} ({d['hi']}): {d['score_10']}/10" for d in ranked_domains]
    )
    return (
        f"You are an expert AI Academic Mentor and Child Development Specialist.\n"
        f"Student: {req.student_name} | Class: {req.course_class} | Subject: {req.subject_name}\n"
        f"Predicted Final Score: {score}/100 | Grade: {grade}\n"
        f"Home Behavior (Parents): {req.home_behavior}\n"
        f"School Behavior (Teachers): {req.school_behavior}\n\n"
        f"12-Point Diagnostic Assessment (Weakest to Strongest):\n{domain_lines}\n\n"
        f"Provide:\n"
        f"1. A dedicated 'Parent & Teacher Behavioral Guidance Box' analyzing home vs school behavior with actionable advice.\n"
        f"2. A bilingual (English + Hindi) future-ready developmental solution plan covering ALL 12 points."
    )

# 4. Agar API key na ho to local smart advisor se solutions banana
def _local_advisor_plan(req, ranked_domains):
    playbooks = {
        "academic_attendance": "Maintain >=85% attendance; cover missed notes within 24 hrs. (नियमित कक्षा जाएं और छूटे नोट्स तुरंत पूरा करें।)",
        "study_habits_hours": "Follow daily 45-min deep study blocks + weekly self-tests. (रोज़ाना 45 मिनट फोकस पढ़ाई और साप्ताहिक टेस्ट दें।)",
        "lifestyle_sleep_hours": "Keep a fixed 7.5-hour sleep routine for sharp memory. (तेज़ याददाश्त के लिए 7.5 घंटे की नियमित नींद लें।)",
        "environment_support": "Set up a quiet study corner with family support. (घर पर शांत पढ़ाई की जगह बनाएं और परिवार का सहयोग लें।)",
        "learning_clarity": "Use Feynman technique—understand concepts instead of rote learning. (रटने के बजाय कॉन्सेप्ट समझकर खुद के नोट्स बनाएं।)",
        "time_management": "Solve timed mock papers to boost exam writing speed. (समय प्रबंधन और लिखने की गति बढ़ाने हेतु मॉक टेस्ट हल करें।)",
        "peer_social_index": "Build a focused study group with positive peers. (पढ़ाई के प्रति गंभीर और सकारात्मक दोस्तों की संगति रखें।)",
        "physical_health": "Never skip breakfast; do 20 mins daily exercise/yoga. (सुबह पौष्टिक नाश्ता करें और रोज़ 20 मिनट व्यायाम/योग करें।)",
        "digital_focus_score": "Keep phone on DND while studying; no screens 45 mins before bed. (पढ़ाई के समय फोन दूर रखें और सोने से 45 मिनट पहले स्क्रीन बंद करें।)",
        "subject_confidence": "Master basic prerequisites of feared subjects step-by-step. (कठिन विषयों के बेसिक्स पहले क्लियर करें।)",
        "institutional_alignment": "Clear doubts regularly with teachers and review test mistakes. (शिक्षकों से नियमित डाउट पूछें और टेस्ट की गलतियाँ सुधारें।)",
        "self_belief_goal": "Set clear career goals and reward small weekly milestones. (स्पष्ट करियर लक्ष्य बनाएं और छोटे लक्ष्यों पर खुद को प्रोत्साहित करें।)",
    }

    lines = [
        f"### 👨‍👩‍👧‍👦 Parent & Teacher Behavioral Guidance Box ({req.student_name})",
        f"- **Home Observation (माता-पिता):** {req.home_behavior}",
        f"- **School Observation (शिक्षक):** {req.school_behavior}",
        f"- **AI Joint Suggestion:** Maintain a structured evening study schedule at home while encouraging active doubt-solving in school so both environments reinforce growth.\n",
        f"### 🚀 12-Point Future-Ready Developmental Roadmap\n"
    ]

    for idx, item in enumerate(ranked_domains, 1):
        key = item["key"]
        tag = "PRIORITY FIX" if item["score_10"] < 6.0 else "GROWTH BOOST"
        lines.append(
            f"**{idx}. {item['en']} ({item['hi']}) — [{item['score_10']}/10 | {tag}]**\n"
            f"   → {playbooks[key]}\n"
        )
    return "\n".join(lines)
    # 5. OpenAI API se live jawab (Tokens) mangane wala function
async def _stream_openai(api_key, prompt):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        async with client.stream("POST", "https://openai.com", headers=headers, json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                    chunk = json.loads(line[6:].strip())
                    delta = chunk["choices"].get("delta", {}).get("content", "")
                    if delta:
                        yield delta

# 6. Google Gemini API se live jawab (Tokens) mangane wala function
async def _stream_gemini(api_key, prompt):
    url = f"https://googleapis.com{api_key}"
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    async with httpx.AsyncClient(timeout=45.0) as client:
        async with client.stream("POST", url, json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    chunk = json.loads(line[6:].strip())
                    for cand in chunk.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            if part.get("text"):
                                yield part["text"]

# 7. Cache aur Frontend folder ka rasta set karna
semantic_cache = TTLCache(maxsize=512, ttl=3600)
# FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "Frontend") if hasattr(sys, "_MEIPASS") else os.path.abspath(os.path.join(BASE_DIR, "..", "Frontend"))

# 8. School ki CSV ya Excel file upload karke students ka data nikalne ka rasta
@app.post("/api/upload-school-data")
async def upload_school_data(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="Sirf CSV ya Excel (.xlsx) file upload karein.")

        df = df.fillna("")
        return {
            "columns": list(df.columns),
            "records": df.to_dict(orient="records"),
            "total_students": len(df)
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File padhne me error: {str(exc)}")

# 9. Mukhya AI Prediction aur Live Scorecard Streaming ka rasta
@app.post("/api/predict-stream")
async def predict_and_stream(req: StudentAssessmentRequest):
    loop = asyncio.get_running_loop()
    features = {col: getattr(req, col) for col in FEATURE_COLUMNS}
    ml_res = await loop.run_in_executor(None, engine.predict, features)

    key_str = json.dumps({**features, "home": req.home_behavior, "school": req.school_behavior}, sort_keys=True)
    ckey = hashlib.sha256(key_str.encode()).hexdigest()

    resolved_key = (req.api_key or "").strip()
    provider = "deterministic"
    if resolved_key.startswith("sk-"):
        provider = "openai"
    elif resolved_key.startswith("AIza"):
        provider = "gemini"

    async def event_generator():
        # Pehle turant Scorecard bhejna
        scorecard_payload = {
            "type": "scorecard",
            "date": str(date.today()),
            "student_name": req.student_name,
            "roll_no": req.roll_no,
            "course_class": req.course_class,
            "subject_name": req.subject_name,
            "custom_headings": req.custom_headings or {},
            "home_behavior": req.home_behavior,
            "school_behavior": req.school_behavior,
            **ml_res,
            "provider_active": provider,
        }
        yield f"data: {json.dumps(scorecard_payload)}\n\n"

        # Agar pehle se cache me jawab hai to wahi bhej dena
        if ckey in semantic_cache:
            cached = semantic_cache[ckey]
            for i in range(0, len(cached), 50):
                yield f"data: {json.dumps({'type': 'token', 'content': cached[i:i+50]})}\n\n"
                await asyncio.sleep(0.005)
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        # Live AI API se 12-point solutions mangana
        prompt = _build_prompt(req, ml_res["predicted_score"], ml_res["grade"], ml_res["weakest_domains"])
        accumulated = []
        try:
            if provider == "openai":
                async for tok in _stream_openai(resolved_key, prompt):
                    accumulated.append(tok)
                    yield f"data: {json.dumps({'type': 'token', 'content': tok})}\n\n"
            elif provider == "gemini":
                async for tok in _stream_gemini(resolved_key, prompt):
                    accumulated.append(tok)
                    yield f"data: {json.dumps({'type': 'token', 'content': tok})}\n\n"
            else:
                raise ValueError("Local advisor")
        except Exception:
            if not accumulated:
                fallback = _local_advisor_plan(req, ml_res["weakest_domains"])
                for i in range(0, len(fallback), 45):
                    chunk = fallback[i:i+45]
                    accumulated.append(chunk)
                    yield f"data: {json.dumps({'type': 'token', 'content': chunk})}\n\n"
                    await asyncio.sleep(0.008)

        if accumulated:
            semantic_cache[ckey] = "".join(accumulated)
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# 10. Website (Frontend) dikhane ka rasta
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
async def serve_spa():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)
    return FileResponse(index_path)

