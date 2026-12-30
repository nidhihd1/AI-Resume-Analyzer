import fitz
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import wave
from pathlib import Path
import json
import os
import requests
from contextvars import ContextVar
from functools import wraps
import inspect
import tempfile
import uuid
import copy
import re
import time
from datetime import datetime

import firebase_admin
from firebase_admin import credentials, firestore

from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.units import inch


# Hosted AI (Groq). Model names can be changed with environment variables.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_URL = "https://api.groq.com/openai/v1"
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")


def groq_post(path, **kwargs):
    if not GROQ_API_KEY:
        raise gr.Error("GROQ_API_KEY is not set on the server.")
    for attempt in range(3):
        try:
            response = requests.post(
                f"{GROQ_URL}/{path}",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                timeout=90, **kwargs
            )
        except requests.RequestException:
            raise gr.Error("Could not reach the AI service. Please retry.")
        if response.status_code != 429:
            break
        wait = float(response.headers.get("retry-after", 5))
        if wait > 30 or attempt == 2:
            raise gr.Error("The free AI limit has been reached. Please try again later.")
        time.sleep(wait)
    if not response.ok:
        print("Groq error:", response.status_code, response.text[:500])
        raise gr.Error(f"The AI service returned an error ({response.status_code}).")
    return response.json()


# ============================================================
# FIREBASE / FIRESTORE
# ============================================================

FIREBASE_KEY = Path(os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", str(Path(__file__).resolve().parent / "serviceAccountKey.json")))

# On Railway the key comes from a variable; locally it comes from the file.
FIREBASE_JSON = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()

if not firebase_admin._apps:
    if FIREBASE_JSON:
        cred = credentials.Certificate(json.loads(FIREBASE_JSON))
    elif FIREBASE_KEY.exists():
        cred = credentials.Certificate(str(FIREBASE_KEY))
    else:
        raise FileNotFoundError("Set FIREBASE_SERVICE_ACCOUNT_JSON or add serviceAccountKey.json")
    firebase_admin.initialize_app(cred)

db = firestore.client()

print("🔥 Firebase Firestore connected.")


def transcribe_audio(audio_data):

    def warn(message):
        gr.Warning(message)
        return gr.update()

    if audio_data is None:
        return warn("Please record an answer first.")

    try:
        import numpy as np

        sample_rate, raw = audio_data
        if raw is None or len(raw) == 0:
            return warn("No audio was recorded.")

        raw = np.asarray(raw)
        audio = raw.astype(np.float32)
        if np.issubdtype(raw.dtype, np.integer):
            audio /= float(np.iinfo(raw.dtype).max)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Whisper expects 16 kHz mono float32.
        target = int(len(audio) * 16000 / sample_rate)
        samples = np.interp(
            np.linspace(0, len(audio) - 1, target),
            np.arange(len(audio)), audio
        ).astype(np.float32)

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
        result = groq_post(
            "audio/transcriptions",
            files={"file": ("answer.wav", buffer.getvalue(), "audio/wav")},
            data={"model": WHISPER_MODEL, "language": "en"},
        )
        transcript = result.get("text", "").strip()

        if not transcript:
            return warn("Could not detect speech. Please record again.")

        # Speech metrics are approximate: duration includes silence and Whisper can
        # normalize filler words. Show them as coaching indicators, not hiring scores.
        duration_seconds = len(audio) / max(int(sample_rate), 1)
        words = re.findall(r"\b[\w']+\b", transcript)
        fillers = re.findall(r"\b(?:um|uh|erm|hmm|actually|basically|literally)\b", transcript, re.I)
        interview_state["voice_metrics"] = {
            "seconds": round(duration_seconds, 1),
            "words": len(words),
            "wpm": round(len(words) * 60 / duration_seconds) if duration_seconds > 0 else 0,
            "fillers": len(fillers),
        }
        return transcript

    except Exception as e:

        gr.Warning(f"Transcription error: {e}")
        return gr.update()


# ============================================================
# GLOBAL INTERVIEW STATE
# ============================================================

INITIAL_INTERVIEW_STATE = {
    "resume": "",
    "job_description": "",
    "vector_db": None,
    "question_number": 0,
    "total_questions": 5,
    "questions": [],
    "answers": [],
    "scores": [],
    "feedback": [],
    "final_report": "",
    "history_saved": False,
    "interview_type": "Technical",
    "voice_metrics": None
}


# Interview state is isolated per Gradio browser session.
_active_interview = ContextVar("active_interview", default=None)
_active_uid = ContextVar("active_uid", default=None)

class InterviewStateProxy:
    def _state(self):
        value = _active_interview.get()
        if value is None:
            raise gr.Error("Please sign in and start an interview.")
        return value
    def __getitem__(self, key): return self._state()[key]
    def __setitem__(self, key, value): self._state()[key] = value
    def get(self, key, default=None): return self._state().get(key, default)

interview_state = InterviewStateProxy()

# Firebase Web API key (not the service account private key).
FIREBASE_WEB_API_KEY = os.getenv("FIREBASE_WEB_API_KEY", "").strip()
FIREBASE_AUTH_URL = "https://identitytoolkit.googleapis.com/v1/accounts:"

def firebase_auth(action, payload):
    if not FIREBASE_WEB_API_KEY:
        raise gr.Error("Set FIREBASE_WEB_API_KEY in your environment before starting the app.")
    try:
        response = requests.post(
            f"{FIREBASE_AUTH_URL}{action}?key={FIREBASE_WEB_API_KEY}",
            json=payload, timeout=20
        )
        result = response.json()
    except (requests.RequestException, ValueError):
        raise gr.Error("Could not reach Firebase Authentication. Check your internet connection.")
    if not response.ok:
        code = result.get("error", {}).get("message", "AUTH_ERROR").split(" : ")[0]
        messages = {
            "EMAIL_EXISTS": "This email already has an account. Please sign in.",
            "INVALID_EMAIL": "Enter a valid email address.",
            "WEAK_PASSWORD": "Choose a stronger password (at least 6 characters).",
            "EMAIL_NOT_FOUND": "Incorrect email or password.",
            "INVALID_PASSWORD": "Incorrect email or password.",
            "INVALID_LOGIN_CREDENTIALS": "Incorrect email or password.",
            "USER_DISABLED": "This account has been disabled.",
            "TOO_MANY_ATTEMPTS_TRY_LATER": "Too many attempts. Try again later.",
            "INVALID_ID_TOKEN": "Session expired. Please sign in again.",
            "TOKEN_EXPIRED": "Session expired. Please sign in again.",
            "OPERATION_NOT_ALLOWED": "Enable Email/Password in Firebase Authentication.",
        }
        raise gr.Error(messages.get(code, "Authentication failed: " + code))
    return result

def store_tokens(session, id_token, refresh_token, expires_in):
    session["token"] = id_token
    session["refresh_token"] = refresh_token
    session["expires_at"] = time.time() + int(expires_in or 3600)


def refresh_session(session):
    """Renew the ID token shortly before it expires. Updates the session in place."""
    if not session or not session.get("refresh_token"):
        return
    if time.time() < session.get("expires_at", 0) - 300:
        return
    try:
        response = requests.post(
            f"https://securetoken.googleapis.com/v1/token?key={FIREBASE_WEB_API_KEY}",
            data={"grant_type": "refresh_token", "refresh_token": session["refresh_token"]},
            timeout=20,
        )
        result = response.json()
    except (requests.RequestException, ValueError):
        raise gr.Error("Could not refresh your session. Check your internet connection and retry.")
    if not response.ok or result.get("user_id") != session.get("uid"):
        raise gr.Error("Session expired. Please sign in again.")
    store_tokens(session, result["id_token"], result["refresh_token"], result.get("expires_in"))


def account_role(uid):
    """Role is read from trusted Firestore data, never from client input."""
    profile = db.collection("users").document(uid).get().to_dict() or {}
    role = str(profile.get("role", "student")).strip()
    if role == "interviewer":
        company_id = str(profile.get("company_id", "")).strip()
        if not company_id or not db.collection("companies").document(company_id).get().exists:
            raise gr.Error("Interviewer account has no valid company. Contact an administrator.")
        return "interviewer", company_id
    return "student", None


def portal_visibility(role):
    return gr.update(visible=role == "student"), gr.update(visible=role == "interviewer")


def create_job(session, title, description, cutoff, attempts):
    uid, company_id = require_role(session, "interviewer")
    if not title.strip() or not description.strip():
        raise gr.Error("Job title and description are required.")
    db.collection("jobs").add({
        "company_id": company_id, "created_by": uid, "title": title.strip(),
        "description": description.strip(), "cutoff": float(cutoff),
        "max_attempts": int(attempts), "status": "open",
        "created_at": firestore.SERVER_TIMESTAMP,
        "screening_questions": [], "screening_question_count": 3,
    })
    return "Job created successfully. It is now available for applications."


def require_role(session, role):
    if not session or not session.get("token"):
        raise gr.Error("Please sign in.")
    refresh_session(session)
    verified = firebase_auth("lookup", {"idToken": session["token"]})
    users = verified.get("users", [])
    if not users or users[0].get("localId") != session.get("uid"):
        raise gr.Error("Session expired. Sign in again.")
    actual_role, company_id = account_role(session["uid"])
    if actual_role != role:
        raise gr.Error("Access denied for this account role.")
    return session["uid"], company_id


def render_table(headers, rows, empty, pills=()):
    """Readable, wrapping table. All cell text is escaped."""
    from html import escape as esc
    if not rows:
        return f'<div class="cf-empty">{esc(empty)}</div>'

    def tone(value):
        v = value.lower()
        if v.startswith(("not shortlisted", "not met")):
            return "bad"
        if v.startswith(("shortlisted", "met")):
            return "good"
        if any(w in v for w in ("pending", "progress", "awaiting", "completed", "applied")):
            return "wait"
        return "plain"

    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = ""
        for i, (header, value) in enumerate(zip(headers, row)):
            text = esc(str(value))
            if header in pills and str(value) != "\u2014":
                text = f'<span class="cf-pill {tone(str(value))}">{text}</span>'
            kind = ' class="cf-main"' if i == 0 else ""
            cells += f'<td{kind} data-label="{esc(header)}">{text}</td>'
        body += f"<tr>{cells}</tr>"
    count = f"{len(rows)} result{'s' if len(rows) != 1 else ''}"
    return (f'<div class="cf-list"><div class="cf-count">{count}</div>'
            f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def list_jobs(session):
    require_role(session, "student")
    rows = []
    for doc in db.collection("jobs").where("status", "==", "open").limit(100).stream():
        job = doc.to_dict()
        rows.append([job.get("title", "Untitled role"), job.get("description", "")[:240].replace("\n", " ") + ("…" if len(job.get("description", "")) > 240 else "")])
    return render_table(["Open position", "Role overview"], rows, "No open jobs right now.")


def student_job_choices(session):
    """Only open jobs; friendly labels, actual IDs kept as dropdown values."""
    require_role(session, "student")
    choices = []
    for doc in db.collection("jobs").where("status", "==", "open").limit(200).stream():
        job = doc.to_dict() or {}
        company_name = ""
        company_id = job.get("company_id")
        if company_id:
            company_doc = db.collection("companies").document(company_id).get()
            company_name = (company_doc.to_dict() or {}).get("name", "") if company_doc.exists else ""
        title = str(job.get("title") or "Untitled job")
        label = f"{title} — {company_name}" if company_name else title
        choices.append((f"{label} · {doc.id[:8]}", doc.id))
    choices.sort(key=lambda x: x[0].lower())
    return gr.update(choices=choices, value=None)


def student_screening_choices(session):
    """Only jobs this student has actually applied for and which remain open."""
    uid, _ = require_role(session, "student")
    choices = []
    for doc in db.collection("applications").where("student_id", "==", uid).limit(500).stream():
        app = doc.to_dict() or {}
        job_id = app.get("job_id")
        if not job_id:
            continue
        snap = db.collection("jobs").document(job_id).get()
        if not snap.exists:
            continue
        job = snap.to_dict() or {}
        if job.get("status") != "open":
            continue
        used = int(app.get("attempts_used", 0))
        allowed = max(1, int(job.get("max_attempts", 1)))
        in_progress = bool(app.get("active_screening_id"))
        if not in_progress and used >= allowed:
            continue
        state = "Resume in progress" if in_progress else f"{allowed-used} attempt(s) left"
        choices.append((f"{job.get('title', 'Untitled job')} — {state}", job_id))
    choices.sort(key=lambda x: x[0].lower())
    return gr.update(choices=choices, value=None)


def recruiter_application_choices(session):
    """Only applications belonging to the authenticated recruiter's company."""
    _, company_id = require_role(session, "interviewer")
    choices = []
    job_names = {}
    for doc in db.collection("applications").where("company_id", "==", company_id).limit(500).stream():
        app = doc.to_dict() or {}
        job_id = app.get("job_id", "")
        if job_id not in job_names:
            job_doc = db.collection("jobs").document(job_id).get() if job_id else None
            job_names[job_id] = (job_doc.to_dict() or {}).get("title", "Job unavailable") if job_doc and job_doc.exists else "Job unavailable"
        uid = str(app.get("student_id") or "")
        user_doc = db.collection("users").document(uid).get() if uid else None
        user = (user_doc.to_dict() or {}) if user_doc and user_doc.exists else {}
        student = user.get("name") or user.get("email") or f"Applicant {uid[:8]}"
        status = str(app.get("status", "applied")).replace("_", " ").title()
        choices.append((f"{student} — {job_names[job_id]} ({status})", doc.id))
    choices.sort(key=lambda x: x[0].lower())
    return gr.update(choices=choices, value=None)


def apply_job(session, job_id):
    uid, _ = require_role(session, "student")
    if not (job_id or "").strip():
        raise gr.Error("Select a job first.")
    job = db.collection("jobs").document(job_id.strip()).get()
    if not job.exists or job.to_dict().get("status") != "open":
        raise gr.Error("Select a valid open job ID.")
    application_id = f"{job.id}_{uid}"
    ref = db.collection("applications").document(application_id)
    if ref.get().exists:
        return "You already applied to this job."
    ref.create({"job_id": job.id, "student_id": uid,
                "company_id": job.to_dict()["company_id"], "status": "applied",
                "created_at": firestore.SERVER_TIMESTAMP, "attempts_used": 0})
    return "Application submitted. Open Company Screening to start your assessment."



def student_applications(session):
    """Show only applications belonging to the signed-in student.

    Shortlisted means a human reviewer has shortlisted the application;
    meeting an AI cutoff alone is not a selection decision.
    """
    uid, _ = require_role(session, "student")
    documents = list(db.collection("applications")
                     .where("student_id", "==", uid).limit(500).stream())
    applications = [(doc.id, doc.to_dict() or {}) for doc in documents]
    applications.sort(key=lambda pair: (
        pair[1].get("created_at") is not None,
        str(pair[1].get("created_at") or "")
    ), reverse=True)

    selected = sum(d.get("status") == "shortlisted" for _, d in applications)
    rejected = sum(d.get("status") == "not_shortlisted" for _, d in applications)
    awaiting = len(applications) - selected - rejected
    completed = sum(d.get("screening_score") is not None for _, d in applications)
    summary = (f"### 📊 Application overview\n"
               f"**Total applied:** {len(applications)}　|　"
               f"**Shortlisted for offline interview:** {selected}　|　"
               f"**Awaiting decision:** {awaiting}　|　"
               f"**Not shortlisted:** {rejected}　|　"
               f"**Screenings completed:** {completed}\n\n"
               "*Shortlisted means the interviewer made a review decision; "
               "an AI score meeting the cutoff is not a selection.*")

    job_ids = {d.get("job_id") for _, d in applications if d.get("job_id")}
    company_ids = {d.get("company_id") for _, d in applications if d.get("company_id")}
    jobs = {}
    companies = {}
    for job_id in job_ids:
        snapshot = db.collection("jobs").document(job_id).get()
        if snapshot.exists:
            jobs[job_id] = snapshot.to_dict() or {}
    for company_id in company_ids:
        snapshot = db.collection("companies").document(company_id).get()
        if snapshot.exists:
            companies[company_id] = snapshot.to_dict() or {}

    labels = {
        "applied": "Applied — screening pending",
        "screening_in_progress": "Screening in progress",
        "screening_completed": "Screening completed — awaiting review",
        "shortlisted": "Shortlisted for offline interview",
        "not_shortlisted": "Not shortlisted",
    }
    rows = []
    for app_id, data in applications:
        job = jobs.get(data.get("job_id"), {})
        company = companies.get(data.get("company_id"), {})
        score = data.get("screening_score")
        cutoff = job.get("cutoff")
        if score is None:
            score_text, cutoff_text = "Not completed", "—"
        else:
            score_text = f"{float(score):.2f}/10"
            meets = data.get("meets_cutoff")
            if meets is None and cutoff is not None:
                meets = float(score) >= float(cutoff)
            cutoff_text = ("Met" if meets else "Not met") if meets is not None else "Unknown"
        created = data.get("created_at")
        applied_on = created.strftime("%d %b %Y") if hasattr(created, "strftime") else "—"
        rows.append([
            job.get("title", "Job unavailable"),
            company.get("name", data.get("company_id", "Unknown company")),
            applied_on,
            score_text,
            cutoff_text,
            labels.get(data.get("status"), str(data.get("status", "Applied")).replace("_", " ").title()),
        ])
    if not applications:
        summary += "\n\nYou haven't applied to any jobs yet. Browse **Company Jobs** to get started."
    return summary, render_table(
        ["Job title", "Company", "Applied on", "AI screening score", "Cutoff", "Application status"],
        rows, "No applications yet.", pills=("Cutoff", "Application status"))


def recruiter_applications(session):
    """Human-readable candidate pipeline; IDs stay internal to review dropdowns."""
    _, company_id = require_role(session, "interviewer")
    rows = []
    job_names, student_names = {}, {}
    for doc in db.collection("applications").where("company_id", "==", company_id).limit(100).stream():
        app = doc.to_dict() or {}
        job_id, student_id = app.get("job_id", ""), app.get("student_id", "")
        if job_id not in job_names:
            snap = db.collection("jobs").document(job_id).get() if job_id else None
            job_names[job_id] = (snap.to_dict() or {}).get("title", "Position unavailable") if snap and snap.exists else "Position unavailable"
        if student_id not in student_names:
            snap = db.collection("users").document(student_id).get() if student_id else None
            user = (snap.to_dict() or {}) if snap and snap.exists else {}
            student_names[student_id] = user.get("name") or user.get("email") or "Candidate"
        score = app.get("screening_score")
        score_text = f"{float(score):.1f}/10" if score is not None else "Not completed"
        status = str(app.get("status", "applied")).replace("_", " ").title()
        rows.append([student_names[student_id], job_names[job_id], status, score_text])
    return render_table(["Candidate", "Position", "Status", "Screening score"], rows,
                        "No applications received yet.", pills=("Status",))

# ============================================================
# COMPANY SCREENING - separate from unlimited practice sessions
# ============================================================
SCREENING_QUESTION_COUNT = 3

def _screening_refs(session, job_id):
    uid, _ = require_role(session, "student")
    job_id = (job_id or "").strip()
    if not job_id:
        raise gr.Error("Select a job first.")
    job_ref = db.collection("jobs").document(job_id)
    job_doc = job_ref.get()
    if not job_doc.exists or job_doc.to_dict().get("status") != "open":
        raise gr.Error("Select a valid open job.")
    app_ref = db.collection("applications").document(f"{job_id}_{uid}")
    app_doc = app_ref.get()
    if not app_doc.exists or app_doc.to_dict().get("student_id") != uid:
        raise gr.Error("Apply to this job before starting its screening.")
    return uid, job_ref, job_doc.to_dict(), app_ref, app_doc.to_dict()


def _parse_screening_score(raw):
    match = re.search(r"SCORE\s*:\s*(10(?:\.0+)?|[0-9](?:\.[0-9]+)?)\s*/\s*10\b", raw, re.I)
    if not match:
        raise gr.Error("AI evaluation did not return a valid SCORE: X/10. Please retry submitting the answer.")
    return round(float(match.group(1)), 2)


def _generate_screening_questions(job):
    description = job.get("description", "")[:7000]
    prompt = f"""You are creating a standardized technical hiring screen.
Job title: {job.get('title', '')}
Job description: {description}
Generate exactly {SCREENING_QUESTION_COUNT} distinct, job-relevant technical questions.
Test different essential competencies. Do not refer to a candidate resume.
Return ONLY a JSON array of {SCREENING_QUESTION_COUNT} question strings, no markdown."""
    raw = ask_ai(prompt).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", raw)
        try:
            parsed = json.loads(match.group(0)) if match else None
        except (ValueError, TypeError):
            parsed = None
    if not isinstance(parsed, list) or len(parsed) != SCREENING_QUESTION_COUNT or any(not isinstance(q, str) or len(q.strip()) < 12 for q in parsed):
        raise gr.Error("Could not generate valid screening questions. Please try again.")
    return [q.strip() for q in parsed]


def start_company_screening(session, job_id):
    uid, job_ref, job, app_ref, application = _screening_refs(session, job_id)
    max_attempts = max(1, int(job.get("max_attempts", 1)))
    if int(application.get("attempts_used", 0)) >= max_attempts:
        raise gr.Error("No screening attempts remain for this job.")
    if application.get("active_screening_id"):
        raise gr.Error("A screening attempt is already in progress. Resume it below.")
    # The question bank is shared across applicants for comparability.
    questions = job.get("screening_questions") or _generate_screening_questions(job)
    @firestore.transactional
    def reserve(transaction):
        job_snap = job_ref.get(transaction=transaction)
        app_snap = app_ref.get(transaction=transaction)
        if not job_snap.exists or not app_snap.exists:
            raise gr.Error("Job or application no longer exists.")
        current_job, current_app = job_snap.to_dict(), app_snap.to_dict()
        if current_job.get("status") != "open":
            raise gr.Error("This job is no longer open.")
        if current_app.get("student_id") != uid:
            raise gr.Error("Access denied.")
        if current_app.get("active_screening_id"):
            raise gr.Error("Screening already in progress. Resume it below.")
        if int(current_app.get("attempts_used", 0)) >= max(1, int(current_job.get("max_attempts", 1))):
            raise gr.Error("No screening attempts remain.")
        saved_questions = current_job.get("screening_questions") or questions
        screening_id = uuid.uuid4().hex
        screening_ref = db.collection("screenings").document(screening_id)
        transaction.set(screening_ref, {
            "job_id": job_ref.id, "company_id": current_job["company_id"],
            "student_id": uid, "application_id": app_ref.id,
            "questions": saved_questions, "answers": [], "scores": [], "feedback": [],
            "status": "in_progress", "created_at": firestore.SERVER_TIMESTAMP,
        })
        transaction.update(app_ref, {
            "attempts_used": int(current_app.get("attempts_used", 0)) + 1,
            "active_screening_id": screening_id, "status": "screening_in_progress",
        })
        if not current_job.get("screening_questions"):
            transaction.update(job_ref, {"screening_questions": saved_questions})
        return screening_id, saved_questions
    screening_id, saved_questions = reserve(db.transaction())
    return screening_id, f"### Question 1 of {len(saved_questions)}", saved_questions[0], "", "Screening started. Submit each answer once."


def resume_company_screening(session, job_id):
    _, _, _, _, application = _screening_refs(session, job_id)
    screening_id = application.get("active_screening_id")
    if not screening_id:
        raise gr.Error("No screening is currently in progress for this job.")
    snap = db.collection("screenings").document(screening_id).get()
    if not snap.exists or snap.to_dict().get("status") != "in_progress":
        raise gr.Error("Screening is not available.")
    data = snap.to_dict()
    index = len(data.get("answers", []))
    questions = data["questions"]
    if index >= len(questions):
        raise gr.Error("Screening is already complete.")
    return screening_id, f"### Question {index + 1} of {len(questions)}", questions[index], "", "Screening resumed."


def submit_company_answer(session, screening_id, answer):
    uid, _ = require_role(session, "student")
    if not screening_id or not (answer or "").strip():
        raise gr.Error("Start a screening and enter an answer first.")
    ref = db.collection("screenings").document(screening_id)
    snap = ref.get()
    if not snap.exists:
        raise gr.Error("Screening not found.")
    data = snap.to_dict()
    if data.get("student_id") != uid or data.get("status") != "in_progress":
        raise gr.Error("You cannot submit an answer to this screening.")
    app_ref = db.collection("applications").document(data["application_id"])
    app_snap = app_ref.get()
    if not app_snap.exists or app_snap.to_dict().get("active_screening_id") != screening_id:
        raise gr.Error("This screening is not active.")
    index = len(data.get("answers", []))
    questions = data["questions"]
    if index >= len(questions):
        raise gr.Error("All questions are already answered.")
    question = questions[index]
    job_snap = db.collection("jobs").document(data["job_id"]).get()
    if not job_snap.exists:
        raise gr.Error("Job no longer exists.")
    job = job_snap.to_dict()
    prompt = f"""You are grading a technical screening answer against the job requirements.
Job description: {job.get('description', '')[:5000]}
Question: {question}
Candidate answer: {(answer or '').strip()[:8000]}
Evaluate technical correctness, relevance, and reasoning. Do not score accent,
identity, demographic traits, or presumed personality. Do not invent evidence.
Return EXACTLY:
SCORE: X/10
FEEDBACK: concise evidence-based feedback."""
    evaluation = ask_ai(prompt)
    score = _parse_screening_score(evaluation)
    @firestore.transactional
    def persist(transaction):
        current_snap = ref.get(transaction=transaction)
        app_current = app_ref.get(transaction=transaction)
        if not current_snap.exists or not app_current.exists:
            raise gr.Error("Screening no longer exists.")
        current = current_snap.to_dict()
        if current.get("status") != "in_progress" or current.get("student_id") != uid or app_current.to_dict().get("active_screening_id") != screening_id:
            raise gr.Error("Screening is no longer active.")
        if len(current.get("answers", [])) != index:
            raise gr.Error("This question was already submitted. Resume to see the next question.")
        answers = current.get("answers", []) + [answer.strip()]
        scores = current.get("scores", []) + [score]
        feedback = current.get("feedback", []) + [evaluation]
        completed = len(answers) == len(current["questions"])
        update = {"answers": answers, "scores": scores, "feedback": feedback}
        if completed:
            average = round(sum(scores) / len(scores), 2)
            cutoff = float(job.get("cutoff", 7))
            update.update({"status": "completed", "average_score": average,
                           "cutoff_at_completion": cutoff, "completed_at": firestore.SERVER_TIMESTAMP})
            transaction.update(app_ref, {
                "status": "screening_completed", "screening_score": average,
                "meets_cutoff": average >= cutoff, "active_screening_id": firestore.DELETE_FIELD,
                "last_screening_id": screening_id,
            })
        transaction.update(ref, update)
        return completed, scores
    completed, scores = persist(db.transaction())
    if completed:
        average = round(sum(scores) / len(scores), 2)
        return "", "### Screening completed", "", "", f"Assessment submitted. AI score: **{average}/10**. The interviewer will review your application."
    return screening_id, f"### Question {index + 2} of {len(questions)}", questions[index + 1], "", "Answer saved. Continue to the next question."


def recruiter_screening_details(session, application_id):
    if not (application_id or "").strip():
        raise gr.Error("Choose a candidate application first.")
    _, company_id = require_role(session, "interviewer")
    snap = db.collection("applications").document((application_id or "").strip()).get()
    if not snap.exists or snap.to_dict().get("company_id") != company_id:
        raise gr.Error("Application not found for your company.")
    application = snap.to_dict()
    screening_id = application.get("last_screening_id")
    if not screening_id:
        return "No completed screening for this application yet."
    screening = db.collection("screenings").document(screening_id).get()
    if not screening.exists or screening.to_dict().get("company_id") != company_id:
        raise gr.Error("Screening report not found.")
    d = screening.to_dict()
    from html import escape as esc_html
    def safe(value):
        return esc_html(str(value)).replace("[", "&#91;").replace("]", "&#93;")
    lines = [f"## Screening report — {d.get('average_score', 'N/A')}/10", f"**Cutoff at completion:** {d.get('cutoff_at_completion', 'N/A')}/10", "**AI scores are advisory; review answers before deciding.**"]
    for i, (q, a, score, fb) in enumerate(zip(d.get("questions", []), d.get("answers", []), d.get("scores", []), d.get("feedback", [])), 1):
        lines.extend([f"### Question {i} — {score}/10", f"**Question:** {safe(q)}", f"**Answer:** {safe(a)}", f"**AI evaluation:** {safe(fb)}"])
    return "\n\n".join(lines)


def recruiter_review_application(session, application_id, decision):
    if not (application_id or "").strip():
        raise gr.Error("Choose a candidate application first.")
    _, company_id = require_role(session, "interviewer")
    if decision not in ("shortlisted", "not_shortlisted"):
        raise gr.Error("Choose a valid review decision.")
    ref = db.collection("applications").document((application_id or "").strip())
    snap = ref.get()
    if not snap.exists or snap.to_dict().get("company_id") != company_id:
        raise gr.Error("Application not found for your company.")
    if snap.to_dict().get("screening_score") is None:
        raise gr.Error("Wait for the student to complete screening before review.")
    ref.update({"status": decision, "reviewed_at": firestore.SERVER_TIMESTAMP})
    return f"Application marked **{decision.replace('_', ' ')}**. This is a human review decision."


def send_verification_email(id_token):
    """Ask Firebase Authentication to send its standard verification email."""
    firebase_auth("sendOobCode", {"requestType": "VERIFY_EMAIL", "idToken": id_token})


def resend_verification(email, password):
    if not email.strip() or not password:
        raise gr.Error("Enter your email and password to resend verification.")
    data = firebase_auth("signInWithPassword", {
        "email": email.strip(), "password": password, "returnSecureToken": True
    })
    lookup = firebase_auth("lookup", {"idToken": data["idToken"]})
    users = lookup.get("users", [])
    if users and users[0].get("emailVerified", False):
        return "Your email is already verified. You can sign in."
    send_verification_email(data["idToken"])
    return "Verification email sent. Check your inbox and spam folder, then sign in."


def load_profile(session):
    if not session or not session.get("token"):
        raise gr.Error("Please sign in first.")
    refresh_session(session)
    data = firebase_auth("lookup", {"idToken": session["token"]})
    user = (data.get("users") or [{}])[0]
    if user.get("localId") != session.get("uid"):
        raise gr.Error("Session expired. Please sign in again.")
    record = db.collection("users").document(session["uid"]).get().to_dict() or {}
    role, _ = account_role(session["uid"])
    name = record.get("name") or user.get("displayName") or ""
    status = "Verified ✓" if user.get("emailVerified") else "Not verified"
    return name, user.get("email", session.get("email", "")), role.title(), status


def update_profile(session, name):
    if not session or not session.get("token"):
        raise gr.Error("Please sign in first.")
    refresh_session(session)
    verified = firebase_auth("lookup", {"idToken": session["token"]})
    if not verified.get("users") or verified["users"][0].get("localId") != session.get("uid"):
        raise gr.Error("Session expired. Please sign in again.")
    name = (name or "").strip()
    if not 2 <= len(name) <= 80:
        raise gr.Error("Name must contain 2–80 characters.")
    firebase_auth("update", {"idToken": session["token"], "displayName": name, "returnSecureToken": True})
    db.collection("users").document(session["uid"]).set({"name": name}, merge=True)
    return "Profile updated successfully."


def resend_profile_verification(session):
    if not session or not session.get("token"):
        raise gr.Error("Please sign in first.")
    refresh_session(session)
    data = firebase_auth("lookup", {"idToken": session["token"]})
    if not data.get("users") or data["users"][0].get("localId") != session.get("uid"):
        raise gr.Error("Session expired. Please sign in again.")
    if data["users"][0].get("emailVerified"):
        return "Your email is already verified."
    send_verification_email(session["token"])
    return "Verification email sent. Open the link in your inbox, then refresh your profile."


def sign_in(email, password):
    data = firebase_auth("signInWithPassword", {
        "email": email.strip(), "password": password, "returnSecureToken": True
    })
    session = {"uid": data["localId"], "email": data.get("email", email.strip())}
    store_tokens(session, data["idToken"], data["refreshToken"], data.get("expiresIn"))
    # Firebase sign-in responses may omit emailVerified; check the account directly.
    refresh_session(session)
    lookup = firebase_auth("lookup", {"idToken": session["token"]})
    users = lookup.get("users", [])
    if not users or users[0].get("localId") != session["uid"]:
        raise gr.Error("Could not validate your account. Please sign in again.")
    if not users[0].get("emailVerified", False):
        raise gr.Error("Please verify your email before signing in. Use 'Resend verification email' below if needed.")
    role, _ = account_role(session["uid"])
    student_ui, recruiter_ui = portal_visibility(role)
    return session, copy.deepcopy(INITIAL_INTERVIEW_STATE), gr.update(visible=False), student_ui, recruiter_ui, f"Signed in as **{session['email']}** ({role})"

def sign_up(name, email, password, confirm):
    if not name.strip(): raise gr.Error("Enter your name.")
    if password != confirm: raise gr.Error("Passwords do not match.")
    if len(password) < 6: raise gr.Error("Password must have at least 6 characters.")
    data = firebase_auth("signUp", {
        "email": email.strip(), "password": password, "returnSecureToken": True
    })
    try:
        firebase_auth("update", {"idToken": data["idToken"], "displayName": name.strip(), "returnSecureToken": True})
    except Exception:
        pass  # Account was created even if display-name update fails.
    session = {"token": data["idToken"], "uid": data["localId"],
               "email": data.get("email", email.strip())}
    db.collection("users").document(session["uid"]).set(
        {"name": name.strip(), "email": session["email"], "role": "student"}, merge=True
    )
    try:
        send_verification_email(data["idToken"])
        message = "Account created! Check your email for the verification link, then sign in."
    except gr.Error:
        message = "Account created, but verification email could not be sent. Use the resend option below."
    return None, copy.deepcopy(INITIAL_INTERVIEW_STATE), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), "", message

def log_out():
    return None, copy.deepcopy(INITIAL_INTERVIEW_STATE), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), ""

def remember_login(session):
    """What the browser keeps so a page refresh does not sign the user out."""
    if not session:
        return gr.skip()
    return {key: session[key] for key in ("uid", "email", "refresh_token")}


def restore_login(saved):
    """Runs on every page load. Signs the user back in from the saved refresh token."""
    unchanged = (gr.skip(),) * 7
    if not saved:
        return unchanged
    try:
        session = {**saved, "expires_at": 0}
        refresh_session(session)
        users = firebase_auth("lookup", {"idToken": session["token"]}).get("users", [])
        if not users or not users[0].get("emailVerified", False):
            return unchanged
        role, _ = account_role(session["uid"])
    except gr.Error as e:
        gr.Warning(f"Could not restore your sign-in: {e.message}")
        return unchanged
    student_ui, recruiter_ui = portal_visibility(role)
    return (session, copy.deepcopy(INITIAL_INTERVIEW_STATE), gr.update(visible=False),
            student_ui, recruiter_ui, f"Signed in as **{session['email']}** ({role})", "")


def show_auth_errors(handler, outputs):
    """Show sign-in/sign-up failures as text under the form, keeping the form usable."""
    @wraps(handler)
    def wrapped(*args):
        try:
            result = handler(*args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            message = getattr(e, "message", None) or str(e)
            failed = f"**Could not continue:** {message}"
            return failed if outputs == 1 else (*[gr.update()] * (outputs - 1), failed)
        if outputs == 1:
            return result
        # sign_in has no status value of its own, so clear the old message.
        return result if len(result) == outputs else (*result, "")
    return wrapped


def authenticated(handler):
    """Adapt authenticated Gradio callbacks without leaking handler signatures.

    Gradio inspects callback signatures to decide how many component values
    to pass and whether to inject a gr.Request. The callback always receives
    auth_session and session_interview before the handler's UI inputs.
    """
    handler_signature = inspect.signature(handler)
    ui_parameters = [
        parameter for parameter in handler_signature.parameters.values()
        if parameter.annotation is not gr.Request
        and parameter.name != "request"
    ]

    def wrapped(session, state, *args):
        if not session or not session.get("token"):
            raise gr.Error("Please sign in first.")
        refresh_session(session)
        verified = firebase_auth("lookup", {"idToken": session["token"]})
        users = verified.get("users", [])
        if not users or users[0].get("localId") != session.get("uid"):
            raise gr.Error("Session expired. Please sign in again.")
        require_role(session, "student")
        if not isinstance(state, dict):
            raise gr.Error("Interview session expired. Please sign in again.")
        t1 = _active_interview.set(state)
        t2 = _active_uid.set(session["uid"])
        try:
            result = handler(*args)
            return (state, *result) if isinstance(result, tuple) else (state, result)
        finally:
            _active_interview.reset(t1)
            _active_uid.reset(t2)

    # Explicitly advertise the *UI* callback signature, not the handler's.
    # This prevents Gradio from substituting a Request for a component value.
    wrapped.__signature__ = inspect.Signature(parameters=[
        inspect.Parameter("session", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("state", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        *[parameter.replace(default=inspect.Parameter.empty)
          for parameter in ui_parameters],
    ])
    wrapped.__name__ = f"authenticated_{handler.__name__}"
    return wrapped


# ============================================================
# INTERVIEW HISTORY STORAGE - FIRESTORE
# ============================================================

def get_user_document(username="default"):
    """
    Return the Firestore document reference for the logged-in user.
    """

    safe_username = "".join(
        c for c in str(username)
        if c.isalnum() or c in "._-"
    ) or "default"

    return db.collection("users").document(safe_username)


def load_interview_history(username="default"):
    """
    Load the latest 20 completed interviews for a user.
    """

    try:
        user_ref = get_user_document(username)

        interviews = (
            user_ref
            .collection("interviews")
            .order_by(
                "created_at",
                direction=firestore.Query.DESCENDING
            )
            .limit(20)
            .stream()
        )

        history = []

        for interview in interviews:
            data = interview.to_dict() or {}
            data["record_id"] = interview.id

            timestamp = data.get("created_at")

            if timestamp is not None:
                try:
                    data["date"] = timestamp.strftime(
                        "%d %b %Y, %I:%M %p"
                    )
                except Exception:
                    data["date"] = str(timestamp)

            history.append(data)

        return history

    except Exception as e:
        print(f"⚠️ Could not load Firestore history: {e}")
        return []


def save_completed_interview(request=None):
    """
    Save the completed interview to Cloud Firestore.
    """

    if interview_state.get("history_saved"):
        return

    scores = interview_state.get("scores", [])

    if not scores:
        return

    try:
        # ----------------------------------------------------
        # Get logged-in Gradio username
        # ----------------------------------------------------

        username = (
            _active_uid.get() or getattr(request, "username", None)
            if request is not None
            else None
        )

        username = _active_uid.get() or username or "default"

        # ----------------------------------------------------
        # Calculate interview statistics
        # ----------------------------------------------------

        average_score = sum(scores) / len(scores)

        interview_data = {
            "created_at": firestore.SERVER_TIMESTAMP,
            "username": username,
            "interview_type": interview_state.get("interview_type", "Technical"),
            "difficulty": interview_state.get("difficulty", "Medium"),

            "job_description": interview_state.get(
                "job_description",
                ""
            ),

            "total_questions": interview_state.get(
                "total_questions",
                len(scores)
            ),

            "questions_completed": len(scores),

            "average_score": round(
                average_score,
                1
            ),

            "highest_score": round(
                max(scores),
                1
            ),

            "lowest_score": round(
                min(scores),
                1
            ),

            "scores": [
                round(float(score), 1)
                for score in scores
            ],

            "questions": interview_state.get(
                "questions",
                []
            ),

            "answers": interview_state.get(
                "answers",
                []
            ),

            "feedback": interview_state.get(
                "feedback",
                []
            ),

            "final_report": interview_state.get(
                "final_report",
                ""
            )
        }

        # ----------------------------------------------------
        # Save to Firestore
        # ----------------------------------------------------

        user_ref = get_user_document(username)

        user_ref.collection("interviews").add(
            interview_data
        )

        interview_state["history_saved"] = True

        print(
            f"✅ Interview saved to Firestore for user: {username}"
        )

    except Exception as e:
        print("FIRESTORE SAVE ERROR")
        print(e)
        gr.Warning(
            "Your interview could not be saved to history. "
            "Generate the PDF report now to keep a copy."
        )


# ============================================================
# INTERVIEW HISTORY VIEW (SIGNED-IN USER ONLY)
# ============================================================

def interview_history_choices(session):
    """List saved interviews belonging to the authenticated Firebase user."""
    if not session or not session.get("token") or not session.get("uid"):
        return gr.update(choices=[], value=None), "Sign in to view your interview history."
    refresh_session(session)
    verified = firebase_auth("lookup", {"idToken": session["token"]})
    users = verified.get("users", [])
    if not users or users[0].get("localId") != session["uid"]:
        raise gr.Error("Session expired. Please sign in again.")
    require_role(session, "student")
    history = load_interview_history(session["uid"])
    choices = []
    for item in history:
        date = item.get("date") or "Date pending"
        kind = item.get("interview_type") or "Interview"
        score = item.get("average_score", 0)
        count = item.get("questions_completed", 0)
        label = f"{date}  |  {kind}  |  {count} questions  |  {score}/10"
        choices.append((label, item["record_id"]))
    message = (f"**{len(choices)} recent completed interviews** — select one to review its answers and feedback."
               if choices else "No completed interviews saved yet. Finish an interview to see it here.")
    return gr.update(choices=choices, value=None), message


def interview_history_detail(session, record_id):
    """Fetch a single record using the signed-in UID, never a user-provided UID."""
    if not session or not session.get("token") or not session.get("uid"):
        raise gr.Error("Please sign in first.")
    refresh_session(session)
    verified = firebase_auth("lookup", {"idToken": session["token"]})
    users = verified.get("users", [])
    if not users or users[0].get("localId") != session["uid"]:
        raise gr.Error("Session expired. Please sign in again.")
    require_role(session, "student")
    if not record_id:
        return "Select an interview above to view its details."
    doc = get_user_document(session["uid"]).collection("interviews").document(str(record_id)).get()
    if not doc.exists:
        return "Interview record not found. Refresh your history."
    data = doc.to_dict() or {}
    import html
    esc = lambda value: html.escape(str(value or ""))
    score = data.get("average_score", "—")
    kind = data.get("interview_type", "Interview")
    completed = data.get("questions_completed", 0)
    lines = [f"### {esc(kind)} — {esc(score)}/10 average",
             f"**Questions completed:** {esc(completed)}  |  **Difficulty:** {esc(data.get('difficulty', 'Not recorded'))}"]
    questions = data.get("questions") or []
    answers = data.get("answers") or []
    feedback = data.get("feedback") or []
    scores = data.get("scores") or []
    for i, question in enumerate(questions):
        lines.append(f"#### Question {i + 1}: {esc(question)}")
        if i < len(scores):
            lines.append(f"**Score:** {esc(scores[i])}/10")
        lines.append(f"**Your answer:**\n\n{esc(answers[i]) if i < len(answers) else 'Not recorded'}")
        if i < len(feedback):
            lines.append(f"**AI feedback:**\n\n{esc(feedback[i])}")
        lines.append("---")
    if data.get("final_report"):
        lines.append("### Final report\n\n" + esc(data["final_report"]))
    return "\n\n".join(lines)


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_resume_text(pdf_path):

    document = fitz.open(pdf_path)

    text = ""

    for page in document:
        text += page.get_text()

    document.close()

    return text


# ============================================================
# CREATE RESUME VECTOR DATABASE
# ============================================================

def create_resume_vector_db(resume_text):
    """Resumes are short, so keep the text itself (capped) instead of a vector index."""
    return resume_text[:8000]


def retrieve_resume_context(vector_db, query):
    return vector_db or ""


# ============================================================
# INTERVIEW SCORE CHART
# ============================================================

def create_score_chart():

    scores = interview_state["scores"]

    if not scores:
        return None

    question_numbers = list(
        range(1, len(scores) + 1)
    )

    fig, ax = plt.subplots(figsize=(8, 4), dpi=110)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.plot(
        question_numbers,
        scores,
        color="#0f6b66",
        linewidth=2.8,
        marker="o",
        markersize=9,
        markerfacecolor="#ffffff",
        markeredgecolor="#b7791f",
        markeredgewidth=2.6,
        zorder=3,
    )
    ax.fill_between(question_numbers, scores, 0, color="#0f6b66", alpha=0.18, zorder=1)

    for x, y in zip(question_numbers, scores):
        ax.annotate(
            f"{y:g}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_ylim(0, 10.8)
    ax.set_xticks(question_numbers)
    ax.set_xlabel("Question", color="#475569", fontsize=10, labelpad=8)
    ax.set_ylabel("Score / 10", color="#475569", fontsize=10, labelpad=8)
    ax.set_title("Interview Performance", loc="left", color="#0f172a", fontsize=13, fontweight="bold", pad=14)
    ax.grid(True, axis="y", color="#e2e8f0", linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#475569", labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")

    fig.tight_layout()
    plt.close(fig)

    return fig


# ============================================================
# INTERVIEW PERFORMANCE DASHBOARD
# ============================================================

def create_dashboard():

    scores = interview_state["scores"]

    if not scores:
        return "No interview data available."

    total = len(scores)

    average = sum(scores) / total

    highest = max(scores)

    lowest = min(scores)

    if average >= 8:
        readiness = "🟢 READY FOR INTERVIEW"
    elif average >= 6:
        readiness = "🟡 ALMOST READY"
    else:
        readiness = "🔴 NEEDS MORE PRACTICE"

    question_scores = ""

    for i, score in enumerate(scores, start=1):

        if score >= 8:
            indicator = "🟢"
        elif score >= 6:
            indicator = "🟡"
        else:
            indicator = "🔴"

        question_scores += (
            f"| Question {i} | "
            f"{indicator} **{score:.1f}/10** |\n"
        )

    job_description = interview_state.get(
        "job_description",
        ""
    )

    if job_description:
        interview_mode = "🎯 Job-Specific Interview"
    else:
        interview_mode = "📄 Resume-Based Interview"

    dashboard = f"""
# 🏆 Interview Performance Dashboard

### {interview_mode}

## ⭐ Overall Score

# {average:.1f} / 10

### {readiness}

---

## 📊 Performance Summary

| Metric | Result |
|---|---:|
| Questions Completed | **{total}** |
| Average Score | **{average:.1f}/10** |
| Highest Score | **{highest:.1f}/10** |
| Lowest Score | **{lowest:.1f}/10** |

---

## 📝 Question-wise Performance

| Question | Score |
|---|---:|
{question_scores}

---

## 🎯 Interview Assessment

"""

    if average >= 8:
        dashboard += """
**Excellent performance.** 🎉

You demonstrated strong technical understanding,
good communication and strong interview readiness.
"""
    elif average >= 6:
        dashboard += """
**Good performance with room for improvement.** 👍

You have a reasonable foundation, but should continue
practicing the weaker areas before your interview.
"""
    else:
        dashboard += """
**More preparation is recommended.** 📚

Focus on strengthening technical knowledge,
answer structure and communication before interviews.
"""

    return dashboard


# ============================================================
# OLLAMA FUNCTION
# ============================================================

def ask_ai(prompt):
    result = groq_post("chat/completions", json={
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    })
    return result["choices"][0]["message"]["content"] or ""


# ============================================================
# RESUME ANALYZER
# ============================================================

def analyze_resume(pdf_file):

    if pdf_file is None:
        return "⚠️ Please upload a resume."

    try:

        resume_text = extract_resume_text(pdf_file)

        if not resume_text.strip():
            return "⚠️ Could not extract text from this PDF."

        prompt = f"""
You are an expert AI Resume Analyzer and Career Advisor.

Analyze the following resume carefully.

RESUME:
{resume_text}

Return the analysis using EXACTLY these sections:

# Resume Score

Give an overall score out of 100.

# Candidate Summary

Give a concise professional summary.

# Technical Skills

Group the technical skills into categories.

# Soft Skills

List relevant soft skills.

# Education

Summarize education.

# Projects

List important projects and technologies used.

# Experience

Summarize internships, hackathons and professional experience.

# Strengths

Give the 5 strongest aspects of the resume.

# Areas for Improvement

Give the 5 most important weaknesses or areas that can be improved.

# Missing Skills

Identify useful skills that appear to be missing.

# ATS Recommendations

Give practical recommendations to make the resume more ATS-friendly.

# Final Recommendation

Give a short conclusion about the candidate's current resume.

Do not invent information that does not exist in the resume.
"""

        return ask_ai(prompt)

    except Exception as e:

        return f"""
# ❌ Error

Something went wrong while analyzing the resume.

Error:

{e}
"""


def analyze_resume_sections(pdf_file):
    """Present the existing AI report in scannable sections; no additional model call."""
    report = analyze_resume(pdf_file)
    if not report or report.lstrip().startswith(("# ❌", "⚠️")):
        return report, "", "", ""
    parts = re.split(r"(?m)^#{1,3}\s+(.+?)\s*$", report)
    sections = {}
    for i in range(1, len(parts)-1, 2):
        sections[parts[i].strip().lower()] = parts[i+1].strip()
    def render(names):
        return "\n\n".join(
            f"### {name}\n\n{sections[name.lower()]}"
            for name in names if name.lower() in sections
        ) or "No structured results were returned for this section. Check the full report."
    overview = render(["Resume Score", "Candidate Summary", "Final Recommendation"])
    strengths = render(["Technical Skills", "Soft Skills", "Education", "Projects", "Experience", "Strengths"])
    actions = render(["Areas for Improvement", "Missing Skills", "ATS Recommendations"])
    return overview, strengths, actions, report


# ============================================================
# ADVANCED JOB MATCHER
# ============================================================

def recommend_open_jobs(session, pdf_file):
    """Rank currently open Firestore jobs by resume evidence, not selection probability."""
    uid, _ = require_role(session, "student")
    if not pdf_file:
        raise gr.Error("Upload your resume PDF to discover matching open jobs.")
    resume = extract_resume_text(pdf_file)
    if not (resume or "").strip():
        raise gr.Error("Could not read text from this PDF. Try a text-based resume.")
    stop = {"the", "and", "for", "with", "from", "this", "that", "you", "your", "our", "are", "will", "have", "has", "job", "role", "work", "team", "years", "experience", "skills", "skill", "required", "preferred", "looking", "ability", "strong", "good", "knowledge", "candidate", "including", "using", "based", "development", "developer", "intern", "position", "company", "must", "can", "all", "any", "not", "but", "about", "into", "such", "their", "they", "who", "which", "other", "more", "than", "one", "two", "three"}
    def terms(value):
        return {w for w in re.findall(r"[a-z][a-z0-9+#.]{1,}", (value or "").lower()) if w not in stop and len(w) > 2}
    resume_terms = terms(resume)
    applied = {d.to_dict().get("job_id") for d in db.collection("applications").where("student_id", "==", uid).limit(500).stream()}
    results = []
    for doc in db.collection("jobs").where("status", "==", "open").limit(200).stream():
        job = doc.to_dict() or {}
        description = job.get("description", "")
        keywords = terms(job.get("title", "") + " " + description)
        overlap = keywords & resume_terms
        # Weighted coverage is a transparent keyword heuristic, not an AI hiring score.
        score = round(100 * len(overlap) / max(len(keywords), 1))
        results.append((score, len(overlap), doc.id, job, overlap, keywords - resume_terms))
    results.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not results:
        return "### No open jobs yet\nThere are currently no open jobs published on this platform.", "", gr.update(choices=[], value=None), ""
    lines = ["### Open jobs matched to your resume", "Matches are ranked by overlapping resume and job-description keywords. **Match % is a keyword coverage estimate, not a hiring prediction.**", "Only currently open jobs published by interviewers on this platform are included. Check each job's details before applying."]
    rows = []
    for score, _, job_id, job, overlap, missing in results[:30]:
        title = str(job.get("title", "Untitled role")).replace("\n", " ")
        state = "Already applied" if job_id in applied else "Open for application"
        rows.append([job_id, title, f"{score}%", state, ", ".join(sorted(overlap)[:8]) or "No clear keyword overlap"])
    lines.append(f"**{len(results)} open roles found** · Showing the top {len(rows)}. Select a role below to inspect keyword gaps and apply directly.")
    choices = [(f"{job.get('title', 'Untitled role')} · {job_id}", job_id) for _, _, job_id, job, _, _ in results[:30]]
    table = render_table(
        ["Job title", "Keyword match", "Application status", "Matching keywords"],
        [row[1:] for row in rows], "No matches found.", pills=("Application status",))
    return "\n\n".join(lines), table, gr.update(choices=choices, value=choices[0][1] if choices else None), "Select a job to review its keyword coverage."


def selected_job_skill_gap(session, pdf_file, job_id):
    """Explain visible keyword overlap, not an assessment of a person's abilities."""
    require_role(session, "student")
    if not pdf_file or not job_id:
        return "Upload a resume, find matching jobs, and select a job first."
    job_snap = db.collection("jobs").document(str(job_id).strip()).get()
    if not job_snap.exists or (job_snap.to_dict() or {}).get("status") != "open":
        return "This job is no longer open. Refresh recommendations."
    resume_text = extract_resume_text(pdf_file)
    if not (resume_text or "").strip():
        raise gr.Error("Could not read text from your PDF resume.")
    job = job_snap.to_dict() or {}
    # Extract keyword evidence from the job description; avoid inventing a skill ontology.
    stop = {"the", "and", "for", "with", "from", "this", "that", "you", "your", "our", "are", "will", "have", "has", "job", "role", "work", "team", "years", "experience", "skills", "skill", "required", "preferred", "looking", "ability", "strong", "good", "knowledge", "candidate", "including", "using", "based", "development", "developer", "intern", "position", "company", "must", "can", "all", "any", "not", "but", "about", "into", "such", "their", "they", "who", "which", "other", "more", "than", "one", "two", "three"}
    def terms(value):
        return {w for w in re.findall(r"[a-z][a-z0-9+#.]{1,}", (value or "").lower()) if w not in stop and len(w) > 2}
    expected = terms(job.get("title", "") + " " + job.get("description", ""))
    present = terms(resume_text)
    matched = sorted(expected & present)
    missing = sorted(expected - present)
    pct = round(100 * len(matched) / max(1, len(expected)))
    title = str(job.get("title", "Open role")).replace("\n", " ")
    return (f"### Skill-gap insights · {title}\n\n"
            f"**Keyword coverage:** {pct}% ({len(matched)} of {len(expected)} job-description terms)\n\n"
            f"**Found in your resume:** {', '.join(matched[:18]) or 'No clear keyword matches'}\n\n"
            f"**Not found in your resume:** {', '.join(missing[:18]) or 'No unmatched keywords'}\n\n"
            "**Next steps:** Check the missing terms against your actual experience. If you have that experience, describe it accurately in your resume. If not, prioritize learning the relevant skills and building evidence through projects.\n\n"
            "*A missing term does not prove you lack the skill. This is a transparent keyword comparison, not a hiring decision or verified skills assessment.*")


def apply_recommended_job(session, job_id):
    """Reuse the existing authenticated application path and duplicate prevention."""
    if not job_id:
        raise gr.Error("Select a recommended job first.")
    return apply_job(session, job_id)


def match_job(pdf_file, job_description):

    if pdf_file is None:
        return "⚠️ Please upload your resume."

    if not job_description.strip():
        return "⚠️ Please paste the job description."

    try:

        resume_text = extract_resume_text(pdf_file)

        if not resume_text.strip():
            return "⚠️ Could not extract text from the resume."

        prompt = f"""
You are an expert AI Recruitment and Career Advisor.

Compare the candidate's resume with the job description.

================ RESUME ================

{resume_text}

================ JOB DESCRIPTION ================

{job_description}

Provide:

# Job Match Score

Give a score from 0 to 100 and briefly explain it.

# Matching Skills

List skills present in both the resume and job description.

# Missing Skills

List important job requirements that are not clearly
present in the resume.

# Skill Gap Analysis

Rank the gaps as:

1. High Priority
2. Medium Priority
3. Low Priority

# Relevant Experience

Identify projects, internships, coursework or experience
that are relevant to this job.

# ATS Keyword Comparison

## Keywords Already Present

List important matching keywords.

## Missing Keywords

List important keywords absent from the resume.

Do not recommend keywords unrelated to the candidate.

# Learning Recommendations

Recommend skills or technologies the candidate should learn.

# Resume Recommendations

Suggest specific changes to improve the resume for this role.

# Hiring Perspective

Answer:

1. Would you shortlist this candidate?
2. Why?
3. What could prevent shortlisting?
4. What should the candidate improve?

# Final Recommendation

Give a concise final assessment.

Do not invent information.
"""

        return ask_ai(prompt)

    except Exception as e:

        return f"""
# ❌ Error

Something went wrong while comparing the resume and job description.

Error:

{e}
"""


# ============================================================
# START INTERVIEW
# ============================================================

def start_interview(
    pdf_file,
    job_description,
    interview_type,
    difficulty,
    number_of_questions
):

    if pdf_file is None:
        return "⚠️ Please upload your resume.", "", ""

    try:

        # ----------------------------------------------------
        # Convert selected number to integer
        # ----------------------------------------------------

        number_of_questions = int(number_of_questions)

        job_description = (job_description or "").strip()

        # ----------------------------------------------------
        # Extract resume
        # ----------------------------------------------------

        resume_text = extract_resume_text(pdf_file)

        if not resume_text.strip():
            return "⚠️ Could not extract text from the resume.", "", ""

        # ----------------------------------------------------
        # Create FAISS vector database
        # ----------------------------------------------------

        vector_db = create_resume_vector_db(
            resume_text
        )

        # ----------------------------------------------------
        # Store interview information
        # ----------------------------------------------------

        interview_state["resume"] = resume_text

        interview_state["job_description"] = job_description

        interview_state["vector_db"] = vector_db

        interview_state["total_questions"] = number_of_questions

        # ----------------------------------------------------
        # Reset interview
        # ----------------------------------------------------

        interview_state["question_number"] = 1

        interview_state["questions"] = []

        interview_state["answers"] = []

        interview_state["scores"] = []

        interview_state["feedback"] = []
        interview_state["final_report"] = ""
        interview_state["history_saved"] = False
        interview_state["interview_type"] = interview_type
        interview_state["difficulty"] = difficulty
        interview_state["voice_metrics"] = None

        # ----------------------------------------------------
        # Retrieve relevant resume information
        # ----------------------------------------------------

        if job_description:

            query = f"""
            Find resume information relevant to this job description.

            Job Description:
            {job_description}

            Focus on:
            - matching skills
            - projects
            - technologies
            - experience
            - education
            """

        else:

            query = f"""
            Find important information from this resume that can
            be used for a {interview_type} interview at
            {difficulty} difficulty.

            Focus on projects, skills, technologies,
            education and experience.
            """

        relevant_context = retrieve_resume_context(
            vector_db,
            query
        )

        # ----------------------------------------------------
        # Generate first question
        # ----------------------------------------------------

        prompt = f"""
You are conducting a professional software engineering interview.

Relevant information retrieved from the candidate's resume:

{relevant_context}

Interview Type:
{interview_type}

Round-specific guidance:
- Technical: assess technical reasoning and implementation tradeoffs.
- HR: ask about motivation, collaboration, values, and professional situations.
- Behavioral: ask for a real past situation and evaluate Situation, Task, Action, Result (STAR).
- Project Based: probe the candidate's actual project decisions and contributions.
- Mixed: alternate between technical, HR, behavioral and project questions.

Difficulty:
{difficulty}

Target Job Description:
{job_description if job_description else "No specific job description provided."}

This is Question 1 of {number_of_questions}.

Generate ONE interview question.

The question should test the candidate's knowledge,
experience or technical decision-making.

If a job description is provided:

1. Prioritize skills required by the job.
2. Ask about technologies mentioned in the job.
3. Connect questions to projects or experience in the resume.
4. Identify relevant gaps between the resume and job requirements.
5. Do not claim the candidate has experience they do not have.

If no job description is provided, conduct a normal
resume-based interview.

Do not invent technologies or experiences that are not
present in the resume or job description.

Return ONLY the question.
"""

        question = ask_ai(prompt)

        interview_state["questions"].append(
            question
        )

        progress = (
            f"### Question 1 of {number_of_questions}"
        )

        return progress, question, ""

    except Exception as e:

        return (
            f"❌ Error: {e}",
            "",
            ""
        )


# ============================================================
# SUBMIT INTERVIEW ANSWER
# ============================================================

def submit_interview_answer(answer, request: gr.Request = None):

    if not interview_state["resume"]:

        return (
            "⚠️ Please start an interview first.",
            "",
            "",
            "Please start an interview first.",
            "",
            None,
            gr.update()
        )

    if len(interview_state["answers"]) >= interview_state["total_questions"]:
        gr.Warning("This interview is complete. Start a new one to continue.")
        return (gr.update(),) * 7

    if not answer.strip():

        return (
            "⚠️ Please enter your answer.",
            interview_state["questions"][-1],
            answer,
            f"### Question "
            f"{interview_state['question_number']} "
            f"of "
            f"{interview_state['total_questions']}",
            "",
            None,
            gr.update()
        )

    snapshot = {key: list(interview_state[key])
                for key in ("questions", "answers", "scores", "feedback")}
    number_before = interview_state["question_number"]

    try:

        # ----------------------------------------------------
        # Current question
        # ----------------------------------------------------

        current_question = (
            interview_state["questions"][-1]
        )

        resume_text = interview_state["resume"]

        total_questions = (
            interview_state["total_questions"]
        )

        # ----------------------------------------------------
        # Evaluate answer
        # ----------------------------------------------------

        round_type = interview_state.get("interview_type", "Technical")
        star_instruction = (
            "Also assess STAR: Situation, Task, Action, Result. Identify which "
            "elements are evidenced, which are missing, and provide one improved "
            "answer outline WITHOUT inventing achievements."
            if round_type in ("Behavioral", "HR / Behavioral", "HR", "Mixed") else
            "Suggest one specific way to strengthen the answer, grounded in its content."
        )
        evaluation_prompt = f"""
You are an expert software engineering interviewer.

Candidate Resume:

{resume_text}

Interview Question:

{current_question}

Candidate Answer:

{answer}

Evaluate the answer for the {round_type} round.
{star_instruction}
Give actionable, evidence-based coaching; do not infer confidence or personality
from accent, speech rate, or filler words.

Return EXACTLY:

SCORE: X/10

FEEDBACK:
<two or three sentences of feedback on this answer>

STRENGTHS:
List the strongest parts.

IMPROVEMENTS:
List what could be improved.

Do not ask another question.
"""

        evaluation = ask_ai(
            evaluation_prompt
        )

        # ----------------------------------------------------
        # Extract score
        # ----------------------------------------------------

        pattern = r"SCORE[\s:*]*(\d+(?:\.\d+)?)[\s*]*/\s*10"
        match = re.search(pattern, evaluation, re.I)
        if not match:
            evaluation = ask_ai(evaluation_prompt)
            match = re.search(pattern, evaluation, re.I)
        if not match:
            raise ValueError("The model did not return a score. Submit again.")
        score = min(float(match.group(1)), 10.0)

        # Add speech coaching only when this answer came from a recording.
        voice = interview_state.get("voice_metrics")
        if voice and answer.strip():
            pace = voice["wpm"]
            pace_note = ("relatively fast" if pace > 170 else
                         "relatively slow" if pace < 100 else "moderate")
            evaluation += (
                f"\n\n### Voice delivery indicators (approximate)\n"
                f"- Recorded duration: {voice['seconds']} seconds\n"
                f"- Speaking pace: {pace} words/minute ({pace_note})\n"
                f"- Possible filler words in transcript: {voice['fillers']}\n"
                "- These measures depend on transcription accuracy and pauses. "
                "They are coaching aids, not measures of competence.\n"
            )
        interview_state["voice_metrics"] = None

        # ----------------------------------------------------
        # Save interview data
        # ----------------------------------------------------

        interview_state["answers"].append(
            answer
        )

        interview_state["scores"].append(
            score
        )

        interview_state["feedback"].append(
            evaluation
        )

        # ====================================================
        # CHECK IF INTERVIEW IS FINISHED
        # ====================================================

        if (
            interview_state["question_number"]
            >= total_questions
        ):

            final_report = (
                generate_final_report()
            )

            interview_state["final_report"] = final_report

            # Save the completed interview to Cloud Firestore.
            # This does not change the UI.
            save_completed_interview(request)

            dashboard_report = (
                create_dashboard()
            )

            chart = (
                create_score_chart()
            )

            return (
                evaluation,
                "",
                "",
                "### 🏆 Interview Completed",
                dashboard_report,
                chart,
                final_report
            )

        # ====================================================
        # GENERATE NEXT QUESTION USING RAG
        # ====================================================

        interview_state["question_number"] += 1

        question_number = (
            interview_state["question_number"]
        )

        # ----------------------------------------------------
        # Create RAG search query
        # ----------------------------------------------------

        job_description = interview_state["job_description"]

        query = f"""
        Find relevant information from the candidate's resume
        for generating the next interview question.

        Previous interview question:

        {current_question}

        Candidate's previous answer:

        {answer}

        Target Job Description:

        {job_description if job_description else "No specific job description."}

        Find relevant:
        - resume projects
        - technical skills
        - technologies
        - experience
        - achievements
        - job requirements
        - potential skill gaps

        Prioritize information that connects the candidate's
        resume and previous answer with the target job.
        """

        # ----------------------------------------------------
        # Retrieve relevant resume information
        # ----------------------------------------------------

        relevant_context = retrieve_resume_context(
            interview_state["vector_db"],
            query
        )

        # ----------------------------------------------------
        # Generate next question
        # ----------------------------------------------------

        next_question_prompt = f"""
You are an adaptive software engineering interviewer.

You are conducting Question {question_number}
of {total_questions}.

Relevant information retrieved from the candidate's resume:

{relevant_context}

Target Job Description:

{job_description if job_description else "No specific job description provided."}

Previous interview question:

{current_question}

Candidate's previous answer:

{answer}

Generate the next interview question.

Rules:

1. Do not repeat the previous question.

2. Consider the candidate's previous answer.

3. Base the question on the retrieved resume information.

4. If a target job description is provided, make the
   question relevant to that job.

5. Prioritize important skills and technologies required
   by the target job.

6. Connect job requirements to projects or experience
   actually present in the resume.

7. If the candidate lacks a required skill, you may ask
   a conceptual question about that skill.

8. If the previous answer was strong, make the next
   question slightly more challenging.

9. If the previous answer was weak, ask a clarifying
   or foundational question.

10. Do not invent candidate experience.

11. Return ONLY the interview question.

Do not provide an answer.
"""

        next_question = ask_ai(
            next_question_prompt
        )

        interview_state["questions"].append(
            next_question
        )

        # ----------------------------------------------------
        # Update progress
        # ----------------------------------------------------

        progress_text = (
            f"### Question {question_number} "
            f"of {total_questions}"
        )

        # ----------------------------------------------------
        # Return results
        # ----------------------------------------------------

        return (
            evaluation,
            next_question,
            "",
            progress_text,
            "",
            None,
            gr.update()
        )

    except Exception as e:

        for key, value in snapshot.items():
            interview_state[key] = value
        interview_state["question_number"] = number_before
        gr.Warning(f"Could not process that answer: {e}")

        return (
            gr.update(),
            snapshot["questions"][-1],
            answer,
            f"### Question {number_before} of {interview_state['total_questions']}",
            gr.update(),
            gr.update(),
            gr.update()
        )


# ============================================================
# FINAL INTERVIEW REPORT
# ============================================================

def generate_final_report():

    scores = interview_state["scores"]

    if not scores:
        return "No interview data available."

    average_score = (
        sum(scores) / len(scores)
    )

    score_details = ", ".join(
        f"{score:.1f}/10"
        for score in scores
    )

    feedback_text = "\n\n".join(
        interview_state["feedback"]
    )

    total_questions = (
        interview_state["total_questions"]
    )

    prompt = f"""
You are an expert interview evaluator.

The candidate completed a {total_questions}-question
software engineering interview.

Individual Scores:

{score_details}

Average Score:

{average_score:.1f}/10

Interview Feedback:

{feedback_text}

Create a final interview performance report.

Return EXACTLY these sections:

# Overall Score

Give the overall score out of 10.

# Technical Knowledge

Assess the candidate's technical understanding.

# Communication

Assess how clearly and effectively the candidate
communicated their answers.

# Strengths

List the candidate's strongest areas.

# Areas for Improvement

List the most important weaknesses.

# Interview Performance

Describe how the candidate performed overall.

# Recommendations

Give practical advice for improving future interviews.

# Final Verdict

Give a short assessment of interview readiness.
"""

    return ask_ai(prompt)


# ============================================================
# PDF TEXT HELPER
# ============================================================

def pdf_text(value):
    """
    Safely convert arbitrary interview text into ReportLab
    Paragraph-compatible text.
    """
    if value is None:
        return ""

    value = str(value)
    value = value.translate(str.maketrans({
        "\u2014": " - ", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2192": "->", "\u2193": "->",
        "\u2022": "-", "\u2026": "...",
    }))

    # ReportLab's built-in Helvetica font cannot render many Unicode
    # characters such as emojis. Remove unsupported characters so the
    # PDF generation does not fail when Qwen returns emoji/symbols.
    value = value.encode("latin-1", errors="ignore").decode("latin-1")

    # Escape XML-sensitive characters used by ReportLab Paragraph.
    value = escape(value)

    # Basic Markdown formatting that commonly appears in AI output.
    value = value.replace("**", "").replace("\n", "<br/>")

    return value


# ============================================================
# GENERATE DOWNLOADABLE PDF REPORT
# ============================================================

def _generate_pdf_report_impl():

    scores = interview_state["scores"]

    if not scores:
        return None

    pdf_path = str(
        Path(tempfile.gettempdir()) / f"AI_Interview_Report_{uuid.uuid4().hex}.pdf"
    )

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=20,
        spaceAfter=16
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=12,
        spaceAfter=8
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=14,
        spaceAfter=7
    )

    small_style = ParagraphStyle(
        "Small",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=12,
        spaceAfter=5
    )

    story = []

    story.append(
        Paragraph(
            "AI Career Assistant - Interview Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Generated from the completed AI interview session.",
            body_style
        )
    )

    # --------------------------------------------------------
    # Interview summary
    # --------------------------------------------------------

    average = sum(scores) / len(scores)
    highest = max(scores)
    lowest = min(scores)

    if average >= 8:
        readiness = "READY FOR INTERVIEW"
    elif average >= 6:
        readiness = "ALMOST READY"
    else:
        readiness = "NEEDS MORE PRACTICE"

    story.append(
        Paragraph(
            "Interview Summary",
            heading_style
        )
    )

    summary_data = [
        ["Target Job", pdf_text(interview_state["job_description"][:120]) if interview_state["job_description"] else "Not provided"],
        ["Questions Completed", str(len(scores))],
        ["Average Score", f"{average:.1f}/10"],
        ["Highest Score", f"{highest:.1f}/10"],
        ["Lowest Score", f"{lowest:.1f}/10"],
        ["Readiness", readiness]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[1.7 * inch, 4.8 * inch]
    )

    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )

    story.append(summary_table)
    story.append(Spacer(1, 12))

    # --------------------------------------------------------
    # Question scores
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Question-wise Performance",
            heading_style
        )
    )

    score_rows = [["Question", "Score"]]

    for index, score in enumerate(scores, start=1):
        score_rows.append(
            [f"Question {index}", f"{score:.1f}/10"]
        )

    score_table = Table(
        score_rows,
        colWidths=[4.5 * inch, 2.0 * inch]
    )

    score_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (1, 1), (1, -1), "CENTER"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )

    story.append(score_table)
    story.append(PageBreak())

    # --------------------------------------------------------
    # Detailed interview
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Interview Details",
            heading_style
        )
    )

    for index, question_text in enumerate(
        interview_state["questions"][:len(scores)],
        start=1
    ):

        answer_text = (
            interview_state["answers"][index - 1]
            if index - 1 < len(interview_state["answers"])
            else ""
        )

        feedback_text = (
            interview_state["feedback"][index - 1]
            if index - 1 < len(interview_state["feedback"])
            else ""
        )

        score = (
            scores[index - 1]
            if index - 1 < len(scores)
            else 0
        )

        story.append(
            Paragraph(
                f"Question {index} — {score:.1f}/10",
                heading_style
            )
        )

        story.append(
            Paragraph(
                f"<b>Question:</b> {pdf_text(question_text)}",
                body_style
            )
        )

        story.append(
            Paragraph(
                f"<b>Candidate Answer:</b> {pdf_text(answer_text)}",
                body_style
            )
        )

        story.append(
            Paragraph(
                f"<b>AI Feedback:</b> {pdf_text(feedback_text)}",
                body_style
            )
        )

    # --------------------------------------------------------
    # Final AI report
    # --------------------------------------------------------

    final_report = interview_state.get(
        "final_report",
        ""
    )

    if final_report:

        story.append(PageBreak())

        story.append(
            Paragraph(
                "Final AI Assessment",
                heading_style
            )
        )

        # Convert Markdown-style headings into simple PDF headings.
        for line in final_report.splitlines():

            line = line.strip()

            if not line:
                story.append(Spacer(1, 5))
                continue

            if line.startswith("#"):
                heading = line.lstrip("#").strip()

                story.append(
                    Paragraph(
                        pdf_text(heading),
                        heading_style
                    )
                )
            else:
                story.append(
                    Paragraph(
                        pdf_text(line),
                        body_style
                    )
                )

    doc.build(story)

    return pdf_path


def generate_pdf_report():
    """
    Generate the PDF and print the real exception to PowerShell.
    Gradio otherwise displays only a generic 'Error' in the File component.
    """
    try:
        return _generate_pdf_report_impl()
    except Exception as e:
        import traceback
        print("\n" + "=" * 70)
        print("❌ PDF GENERATION ERROR")
        print("=" * 70)
        traceback.print_exc()
        print("=" * 70 + "\n")
        return None


# ============================================================
# RESET INTERVIEW
# ============================================================

def reset_interview():

    interview_state["resume"] = ""

    interview_state["job_description"] = ""

    interview_state["vector_db"] = None

    interview_state["question_number"] = 0

    interview_state["total_questions"] = 5

    interview_state["questions"] = []

    interview_state["answers"] = []

    interview_state["scores"] = []

    interview_state["feedback"] = []

    interview_state["final_report"] = ""
    interview_state["history_saved"] = False

    return (
        "Interview reset.",
        "",
        "",
        "",
        "",
        None,
        "",
        ""
    )


# ============================================================
# CUSTOM UI STYLES
# ============================================================
# Presentation layer only.

def _section(icon, title, description):
    return f'<header class="cf-section"><h2>{title}</h2><p>{description}</p></header>'


def _stage(number, title, description):
    return (f'<div class="cf-stage"><b>{number}</b><div><h3>{title}</h3>'
            f'<span>{description}</span></div></div>')


def _hero(eyebrow, headline, accent, copy, items):
    steps = "".join(
        f'<li><i>{n}</i><b>{title}</b><small>{sub}</small></li>'
        for n, (_, title, sub) in enumerate(items, 1))
    return (f'<section class="cf-hero"><h1>{headline}<br><mark>{accent}</mark></h1>'
            f'<p>{copy}</p><ol>{steps}</ol></section>')


def _ico(name, size=20):
    return ""


_BRAND = '<span class="cf-mark">CF</span>'

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Manrope:wght@400;500;600;700&display=swap');
:root,.dark{
  --ink:#101418;--muted:#5d6670;--deep:#0b2e2a;--deep2:#154a42;--gold:#c8a45d;--paper:#f3f4f2;--line:#dcdfdc;
  --head:'Fraunces',Georgia,serif;
  --body-background-fill:var(--paper);--body-text-color:var(--ink);--body-text-color-subdued:var(--muted);
  --background-fill-primary:#fff;--background-fill-secondary:#f8f9f7;--block-background-fill:#fff;
  --block-border-color:var(--line);--block-radius:6px;--block-label-background-fill:#fff;--block-label-text-color:var(--ink);
  --block-title-text-color:var(--ink);--input-background-fill:#fff;--border-color-primary:var(--line);
  --color-accent:var(--deep2);--color-accent-soft:#e6eeeb;--slider-color:var(--deep2);--link-text-color:var(--deep2);
  --table-even-background-fill:#f8f9f7;--table-odd-background-fill:#fff;--layout-gap:20px;color-scheme:light}
body,.gradio-container{background:var(--paper)!important;color:var(--ink);font-family:'Manrope',system-ui,sans-serif!important}
.gradio-container{width:100%!important;max-width:1180px!important;margin:0 auto!important;padding:20px 20px 60px!important}
.gradio-container footer{display:none!important}
.gradio-container .cf-workspace-tabs,.gradio-container .cf-workspace-tabs>.tabitem,.gradio-container .cf-workspace-tabs>[role='tabpanel']{width:100%!important;box-sizing:border-box;align-self:stretch}
.gradio-container h1,.gradio-container h2,.gradio-container h3{font-family:var(--head)!important;font-weight:500!important;color:var(--ink);letter-spacing:-.015em;line-height:1.12}

.gradio-container button.primary,.gradio-container button.secondary,.gradio-container button.stop{
  min-height:50px;border-radius:4px!important;font:700 15px 'Manrope',sans-serif!important;box-shadow:none!important;transition:background .18s,border-color .18s}
.gradio-container button.primary{background:var(--deep)!important;border:1px solid var(--deep)!important;color:#fff!important}
.gradio-container button.primary:hover{background:var(--deep2)!important}
.gradio-container button.secondary,.gradio-container button.stop{background:#fff!important;border:1px solid var(--ink)!important;color:var(--ink)!important}
.gradio-container button.secondary:hover,.gradio-container button.stop:hover{background:#ebedea!important}
.gradio-container button:focus-visible{outline:3px solid var(--gold)!important;outline-offset:2px}

.gradio-container input:not([type='range']):not([type='checkbox']),.gradio-container textarea{border:1px solid #c6cbc7!important;border-radius:4px!important}
.gradio-container input:focus,.gradio-container textarea:focus{border-color:var(--deep2)!important;box-shadow:0 0 0 3px #d5e4df!important}
.gradio-container span[data-testid='block-info']{font-weight:700}
.gradio-container .upload-box{border:1px dashed var(--deep2)!important;min-height:170px}

.cf-appbar{align-items:center!important;flex-wrap:wrap!important;background:var(--deep);border-radius:8px;padding:14px 22px!important;border-bottom:1px solid rgba(200,164,93,.45)}
.cf-appbar>button{flex:0 0 auto!important;width:auto!important;min-height:38px!important;background:transparent!important;color:#fff!important;border:1px solid rgba(255,255,255,.4)!important}
.cf-appbar>button:hover{background:rgba(255,255,255,.1)!important}
.cf-appbar .cf-brand,.cf-appbar .cf-who,.cf-appbar .cf-who *,.cf-appbar .cf-role{color:#fff!important}
.cf-brand{display:flex;align-items:center;gap:12px;font:500 23px var(--head)}
.cf-mark{display:grid;place-items:center;width:36px;height:36px;border:1px solid var(--gold);color:var(--gold)!important;font:500 15px var(--head)}
.gradio-container .cf-appbar .cf-brand-sub{font:500 13px Manrope;color:#c3d2ce!important}

.cf-hero{background:var(--deep);border-radius:8px;padding:clamp(30px,5vw,60px) clamp(22px,4vw,52px) 32px}
.cf-hero,.cf-hero p,.gradio-container .cf-hero h1{color:#fff!important}
.gradio-container .cf-hero h1{font-size:clamp(38px,5.6vw,68px)!important;margin:0 0 16px}
.cf-hero mark{background:none;color:var(--gold);font-style:italic;padding:0}
.cf-hero p{font-size:17px;opacity:.8;margin:0 0 36px}
.cf-hero ol{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:24px;list-style:none;margin:0;padding:0}
.cf-hero li{margin:0;padding-top:16px;border-top:1px solid rgba(200,164,93,.55)}
.cf-hero li i{display:block;font:500 26px var(--head);color:var(--gold);font-style:normal;margin-bottom:6px}
.cf-hero li b{display:block;color:#fff!important;font-size:16px}
.cf-hero li small{color:rgba(255,255,255,.68);font-size:13.5px}

.cf-workspace-tabs [role='tablist']{height:auto!important;flex-wrap:wrap!important;gap:4px;overflow:visible!important;border-bottom:1px solid var(--line)!important}
.cf-workspace-tabs [role='tablist']::after,.cf-workspace-tabs [role='tab']::after{display:none!important}
.cf-workspace-tabs [role='tab']{height:auto!important;padding:14px 18px!important;border:0!important;border-bottom:3px solid transparent!important;border-radius:0!important;color:var(--muted)!important;font:700 15px 'Manrope'!important;background:transparent!important}
.cf-workspace-tabs [role='tab']:hover{color:var(--ink)!important}
.cf-workspace-tabs [role='tab'][aria-selected='true']{color:var(--deep)!important;border-bottom-color:var(--gold)!important}
.cf-workspace-tabs>.tabitem,.cf-workspace-tabs>[role='tabpanel']{background:#fff!important;border:1px solid var(--line)!important;border-radius:8px!important;padding:clamp(20px,4vw,44px)!important;margin-top:14px}

.cf-workspace-tabs .tabs [role='tab']{padding:9px 8px!important;font-size:13.5px!important}
.cf-section{padding-bottom:18px;border-bottom:2px solid var(--ink)}
.gradio-container .cf-section h2{font-size:36px!important;margin:0 0 6px}
.cf-section p{margin:0;color:var(--muted)}
.cf-stage{display:flex;gap:18px;align-items:baseline;margin-top:22px}
.cf-stage b{font:500 30px var(--head);color:#9a7830}
.gradio-container .cf-stage h3{margin:0;font-size:23px!important}
.cf-stage span{color:var(--muted);font-size:14px}
.cf-card{background:#f8f9f7!important;border:1px solid var(--line);border-radius:6px!important;padding:18px!important}
.cf-tip,.cf-progress{background:#eef2f0;border-left:3px solid var(--gold);padding:12px 16px!important;font-size:14px}
.gradio-container .question-box{background:var(--deep)!important;border:0!important;padding:18px!important}
.gradio-container .question-box span[data-testid='block-info']{background:transparent;color:var(--gold)!important}
.gradio-container .question-box textarea{background:var(--deep)!important;border:0!important;box-shadow:none!important;color:#fff!important;-webkit-text-fill-color:#fff;font:500 22px/1.5 var(--head)!important}
.cf-result,.cf-dashboard{padding:6px 20px!important;border-left:3px solid var(--deep)!important}
.cf-result:not(:has(p,h1,h2,h3,h4,ul,ol,table)),.cf-dashboard:not(:has(p,h1,h2,h3,h4,ul,ol,table)){display:none!important}

#auth-panel{max-width:1060px!important;margin:5vh auto!important;background:#fff;border-radius:8px;box-shadow:0 30px 70px rgba(11,46,42,.18);overflow:hidden;padding:0!important}
#auth-split{gap:0!important;align-items:stretch!important}
#auth-split>div:first-child .html-container{padding:0!important}
.cf-auth-brand{height:100%;box-sizing:border-box;min-height:640px;padding:52px;background:var(--deep);display:flex;flex-direction:column;justify-content:space-between;gap:28px}
.cf-auth-brand,.cf-auth-brand .cf-brand,.cf-auth-brand p,.gradio-container .cf-auth-brand h1{color:#fff!important}
.gradio-container .cf-auth-brand h1{font-size:clamp(38px,4.4vw,56px)!important;margin:0 0 18px}
.cf-auth-brand .cf-grad{color:var(--gold);font-style:italic}
.cf-auth-brand ul{list-style:none;margin:0;padding:0}
.cf-auth-brand li{margin:0;padding:14px 0;border-top:1px solid rgba(200,164,93,.4)}
.cf-auth-brand li b,.cf-auth-brand li small{display:block;color:#fff!important}
.cf-auth-brand li small{opacity:.68}
#auth-form{padding:48px!important;justify-content:center}
.gradio-container #auth-form h3{font-size:34px!important}
.cf-empty{padding:28px;text-align:center;border:1px dashed var(--line);border-radius:8px;color:var(--muted)}
.cf-count{font-size:13px;color:var(--muted);margin-bottom:8px}
.cf-list table{width:100%!important;border-collapse:collapse!important;border:1px solid var(--line)!important;margin:0!important;table-layout:auto}
.cf-list th,.cf-list td{border:0!important;border-bottom:1px solid var(--line)!important;text-align:left;vertical-align:middle;padding:15px 14px!important;overflow-wrap:break-word}
.cf-list th{background:var(--deep)!important;color:#fff!important;font-size:13px;font-weight:700}
.cf-list td{font-size:14.5px;line-height:1.5;color:var(--ink)!important;background:#fff}
.cf-list tbody tr:nth-child(even) td{background:#f8f9f7}
.cf-list tbody tr:hover td{background:#eef2f0}
.cf-list td.cf-main{font-weight:700;font-size:15.5px}
.cf-list td[data-label='Applied on'],.cf-list td[data-label='Cutoff'],.cf-list td[data-label='AI screening score'],.cf-list td[data-label='Keyword match']{white-space:nowrap}
.cf-pill{display:inline-block;padding:4px 10px;border-radius:6px;font-size:13px;font-weight:700;line-height:1.35}
.cf-pill.good{background:#dff1e6;color:#145c36}
.cf-pill.bad{background:#fbe5e3;color:#8f2a22}
.cf-pill.wait{background:#f7eed8;color:#6d5214}
.cf-pill.plain{background:#eceeed;color:#3d444b}
@media(max-width:760px){
.cf-list table,.cf-list tbody,.cf-list tr,.cf-list td{display:block;width:100%!important;box-sizing:border-box}
.cf-list thead{display:none}
.cf-list table{border:0!important}
.cf-list tr{border:1px solid var(--line);border-radius:8px;margin-bottom:12px;overflow:hidden}
.cf-list td{padding:9px 14px!important}
.cf-list td::before{content:attr(data-label);display:block;font-size:12px;font-weight:500;color:var(--muted)}
.cf-list td.cf-main::before{display:none}}
.footer-note{text-align:center;color:var(--muted);font-size:13px}
@media(max-width:700px){.cf-auth-brand{min-height:0;padding:26px}.cf-auth-brand ul,.cf-auth-brand p{display:none}#auth-form{padding:22px!important}.cf-brand-sub{display:none}
.cf-workspace-tabs [role='tab']{padding:10px!important;font-size:14px!important}
.cf-hero ol{grid-template-columns:1fr 1fr;gap:14px}.cf-hero li small,.cf-hero p{display:none}
.cf-appbar>*:not(button){flex:1 1 100%!important;min-width:100%!important}.cf-appbar .cf-who{text-align:left}}
"""


# ============================================================
# GRADIO UI
# ============================================================

# Sidebar tabs wrap vertically instead of collapsing into a "More tabs" menu.
_TABS_WRAP = {"overflow_behavior": "wrap"} if "overflow_behavior" in inspect.signature(gr.Tabs.__init__).parameters else {}
_BLOCKS_FILL = {"fill_width": True} if "fill_width" in inspect.signature(gr.Blocks.__init__).parameters else {}

with gr.Blocks(
    title="CareerFlow | AI Career Assistant",
    **_BLOCKS_FILL,
) as demo:

    auth_session = gr.State(value=None)
    saved_login = gr.BrowserState(
        None, storage_key="careerflow_login",
        # A fixed secret keeps the saved login readable after the app restarts.
        secret=os.getenv("BROWSER_STATE_SECRET", "careerflow-local-dev"),
    )
    session_interview = gr.State(value=lambda: copy.deepcopy(INITIAL_INTERVIEW_STATE))

    # --------------------------------------------------------
    # SIGN IN / SIGN UP
    # --------------------------------------------------------
    with gr.Column(visible=True, elem_id="auth-panel", elem_classes=["auth-panel"]) as auth_panel:
        with gr.Row(elem_id="auth-split", equal_height=True):
            with gr.Column(scale=5, min_width=300):
                gr.HTML(
                    '<div class="cf-auth-brand"><span class="cf-orb o1"></span><span class="cf-orb o2"></span><span class="cf-gridlines"></span>'
                    f'<div class="cf-brand">{_BRAND} CareerFlow</div>'
                    '<div><h1>Walk into every interview <span class="cf-grad">prepared.</span></h1>'
                    '<p>One workspace for students to sharpen their resume and practise, and for recruiters to screen with evidence.</p></div>'
                    '<ul class="cf-auth-points">'
                    f'<li><span class="cf-j-ic">{_ico("file", 19)}</span><span><b>Resume analysis</b><small>Clear strengths, priority fixes and ATS tips.</small></span></li>'
                    f'<li><span class="cf-j-ic">{_ico("mic", 19)}</span><span><b>Mock interviews</b><small>Typed or spoken answers, scored with feedback.</small></span></li>'
                    f'<li><span class="cf-j-ic">{_ico("shield", 19)}</span><span><b>Company screening</b><small>Job-specific assessments reviewed by a person.</small></span></li>'
                    '</ul></div>'
                )
            with gr.Column(scale=5, min_width=300, elem_id="auth-form"):
                gr.Markdown("### Welcome back\nSign in to your account or create a new student account.")
                with gr.Tabs():
                    with gr.Tab("Sign In"):
                        login_email = gr.Textbox(label="Email address", placeholder="you@example.com", elem_classes=["auth-field"], container=True)
                        login_password = gr.Textbox(label="Password", type="password", elem_classes=["auth-field"], container=True)
                        login_button = gr.Button("Sign In", variant="primary")
                    with gr.Tab("Sign Up"):
                        signup_name = gr.Textbox(label="Full name", elem_classes=["auth-field"])
                        signup_email = gr.Textbox(label="Email address", elem_classes=["auth-field"])
                        signup_password = gr.Textbox(label="Password", elem_classes=["auth-field"], type="password")
                        signup_confirm = gr.Textbox(label="Confirm password", elem_classes=["auth-field"], type="password")
                        signup_button = gr.Button("Create Account", variant="primary")
                with gr.Accordion("Resend verification email", open=False):
                    verification_email = gr.Textbox(label="Email address")
                    verification_password = gr.Textbox(label="Password", type="password")
                    resend_verification_button = gr.Button("Send verification link", variant="secondary")
                    verification_message = gr.Markdown()
                signup_status = gr.Markdown()
                gr.Markdown("Your account is secured by Firebase Authentication.", elem_classes=["cf-auth-note"])

    # --------------------------------------------------------
    # RECRUITER WORKSPACE
    # --------------------------------------------------------
    with gr.Column(visible=False) as recruiter_panel:
        with gr.Row(elem_classes=["cf-appbar"]):
            gr.HTML(f'<div class="cf-brand">{_BRAND} CareerFlow <span class="cf-brand-sub">Recruitment hub</span></div>')
            gr.HTML('<span class="cf-role">Recruiter workspace</span>')
            recruiter_logout = gr.Button("Log Out", size="sm", variant="secondary")
        gr.HTML(_hero(
            "Hiring workspace", "Find exceptional talent.", "Hire with clarity.",
            "Publish opportunities, review AI-assisted screening evidence, and make confident, human-led shortlisting decisions.",
            [("plus", "Publish a role", "Set the bar and the cutoff"),
             ("shield", "Screen candidates", "Standardised AI assessments"),
             ("eye", "Review evidence", "Read every answer yourself"),
             ("check", "Shortlist", "You make the final call")],
        ))
        with gr.Tabs(elem_id="recruiter-workspace-tabs", elem_classes=["cf-workspace-tabs"], **_TABS_WRAP):
            with gr.Tab("Profile") as tab_my_profile:
                gr.HTML(_section("user", "Account profile", "Manage your display name and verify your email address."))
                recruiter_profile_refresh = gr.Button("Refresh profile", variant="secondary")
                with gr.Row():
                    recruiter_profile_name = gr.Textbox(label="Full name")
                    recruiter_profile_email = gr.Textbox(label="Email", interactive=False)
                with gr.Row():
                    recruiter_profile_role = gr.Textbox(label="Account type", interactive=False)
                    recruiter_profile_status = gr.Textbox(label="Email verification", interactive=False)
                with gr.Row():
                    recruiter_profile_save = gr.Button("Save profile", variant="primary")
                    recruiter_profile_verify = gr.Button("Resend verification email", variant="secondary")
                recruiter_profile_feedback = gr.Markdown()
                recruiter_profile_refresh.click(load_profile, [auth_session],
                    [recruiter_profile_name, recruiter_profile_email, recruiter_profile_role, recruiter_profile_status])
                recruiter_profile_save.click(update_profile, [auth_session, recruiter_profile_name], [recruiter_profile_feedback])
                recruiter_profile_verify.click(resend_profile_verification, [auth_session], [recruiter_profile_feedback])

            with gr.Tab("Post a job") as tab_publish_job:
                gr.HTML(_section("plus", "Create a job opening", "Set the requirements and screening threshold for this role."))
                with gr.Row():
                    with gr.Column(scale=3):
                        job_title = gr.Textbox(label="Job title", placeholder="e.g. Backend Engineer", info="Shown to students as the position name.")
                        job_description_recruiter = gr.Textbox(label="Job description", lines=9, placeholder="Responsibilities, required skills, tools and anything candidates should know...", info="Screening questions are generated from this text.")
                    with gr.Column(scale=2, elem_classes=["cf-card"]):
                        gr.Markdown("### Screening settings\nSet transparent expectations for applicants.")
                        job_cutoff = gr.Slider(0, 10, value=7, step=0.5, label="Screening cutoff / 10")
                        job_attempts = gr.Slider(1, 3, value=1, step=1, label="Maximum attempts")
                create_job_button = gr.Button("Publish job", variant="primary")
                job_status = gr.Markdown()
                create_job_button.click(create_job, [auth_session, job_title, job_description_recruiter, job_cutoff, job_attempts], job_status)

            with gr.Tab("Candidates") as tab_candidate_applications:
                gr.HTML(_section("users", "Candidate pipeline", "Review screening evidence and record a human shortlisting decision."))
                refresh_applications = gr.Button("Refresh applications")
                application_table = gr.HTML()
                refresh_applications.click(recruiter_applications, [auth_session], [application_table])
                gr.HTML(_stage(1, "Choose a candidate", "Select an application to read its screening report."))
                review_application_id = gr.Dropdown(label="Choose a candidate application", choices=[], interactive=True)
                refresh_application_choices = gr.Button("Refresh application choices")
                refresh_application_choices.click(recruiter_application_choices, [auth_session], [review_application_id])
                refresh_applications.click(recruiter_application_choices, [auth_session], [review_application_id])
                tab_candidate_applications.select(recruiter_applications, [auth_session], [application_table])
                tab_candidate_applications.select(recruiter_application_choices, [auth_session], [review_application_id])
                report_button = gr.Button("View completed screening report")
                report_output = gr.Markdown()
                report_button.click(recruiter_screening_details, [auth_session, review_application_id], [report_output])
                gr.HTML(_stage(2, "Record your decision", "AI scores are advisory. The shortlisting decision is yours."))
                review_decision = gr.Dropdown(choices=["shortlisted", "not_shortlisted"], label="Human review decision", value="shortlisted")
                review_button = gr.Button("Save review decision", variant="primary")
                review_status = gr.Markdown()
                review_button.click(recruiter_review_application, [auth_session, review_application_id, review_decision], [review_status]).then(recruiter_application_choices, [auth_session], [review_application_id])

    # --------------------------------------------------------
    # STUDENT WORKSPACE
    # --------------------------------------------------------
    with gr.Column(visible=False) as app_panel:
        with gr.Row(elem_classes=["cf-appbar"]):
            gr.HTML(f'<div class="cf-brand">{_BRAND} CareerFlow <span class="cf-brand-sub">Candidate hub</span></div>')
            signed_in_message = gr.Markdown(elem_classes=["cf-who"])
            logout_button = gr.Button("Log Out", size="sm", variant="secondary")
        gr.HTML(_hero(
            "", "Your next role,", "well prepared.",
            "New here? Follow these four steps using the tabs below.",
            [("file", "Check your resume", "Upload a PDF in Resume"),
             ("mic", "Practise", "Mock questions in Interview"),
             ("target", "Apply", "Pick a role in Jobs"),
             ("list", "Track", "See status in My applications")],
        ))
        with gr.Tabs(elem_id="student-workspace-tabs", elem_classes=["cf-workspace-tabs"], selected="resume", **_TABS_WRAP):
            with gr.Tab("Profile") as tab_my_profile:
                gr.HTML(_section("user", "Account profile", "Manage your display name and verify your email address."))
                student_profile_refresh = gr.Button("Refresh profile", variant="secondary")
                with gr.Row():
                    student_profile_name = gr.Textbox(label="Full name")
                    student_profile_email = gr.Textbox(label="Email", interactive=False)
                with gr.Row():
                    student_profile_role = gr.Textbox(label="Account type", interactive=False)
                    student_profile_status = gr.Textbox(label="Email verification", interactive=False)
                with gr.Row():
                    student_profile_save = gr.Button("Save profile", variant="primary")
                    student_profile_verify = gr.Button("Resend verification email", variant="secondary")
                student_profile_feedback = gr.Markdown()
                student_profile_refresh.click(load_profile, [auth_session],
                    [student_profile_name, student_profile_email, student_profile_role, student_profile_status])
                student_profile_save.click(update_profile, [auth_session, student_profile_name], [student_profile_feedback])
                student_profile_verify.click(resend_profile_verification, [auth_session], [student_profile_feedback])

            with gr.Tab("Jobs") as tab_company_jobs:
                gr.HTML(_section("brief", "Explore opportunities", "Browse active openings and apply to roles that match your interests."))
                refresh_jobs = gr.Button("Refresh jobs")
                jobs_table = gr.HTML()
                refresh_jobs.click(list_jobs, [auth_session], [jobs_table])
                gr.HTML(_stage(1, "Pick a role and apply", "Choose from the open jobs list, then submit your application."))
                application_job_id = gr.Dropdown(label="Select an open job", choices=[], interactive=True)
                refresh_job_choices = gr.Button("Refresh job choices")
                refresh_job_choices.click(student_job_choices, [auth_session], [application_job_id])
                refresh_jobs.click(student_job_choices, [auth_session], [application_job_id])
                tab_company_jobs.select(list_jobs, [auth_session], [jobs_table])
                tab_company_jobs.select(student_job_choices, [auth_session], [application_job_id])
                apply_button = gr.Button("Apply", variant="primary")
                apply_status = gr.Markdown()
                apply_button.click(apply_job, [auth_session, application_job_id], [apply_status])

            with gr.Tab("My applications") as tab_my_applications:
                gr.HTML(_section("list", "My applications", "Track every application, assessment score, and recruiter decision in one place."))
                my_applications_refresh = gr.Button("Refresh my applications", variant="primary")
                my_applications_summary = gr.Markdown("Click **Refresh my applications** to load your progress.")
                my_applications_table = gr.HTML()
                tab_my_applications.select(student_applications, [auth_session],
                    [my_applications_summary, my_applications_table])
                my_applications_refresh.click(
                    student_applications, [auth_session],
                    [my_applications_summary, my_applications_table],
                )

            with gr.Tab("Screening") as tab_company_screening:
                gr.HTML(_section("shield", "Company screening", "Take a job-specific assessment. Attempts are limited, and an interviewer reviews the results."))
                gr.HTML(_stage(1, "Choose your assessment", "Only jobs you have applied to appear here."))
                screening_job_id = gr.Dropdown(label="Select a job you applied to", choices=[], interactive=True)
                refresh_screening_choices = gr.Button("Refresh eligible screenings")
                refresh_screening_choices.click(student_screening_choices, [auth_session], [screening_job_id])
                tab_company_screening.select(student_screening_choices, [auth_session], [screening_job_id])
                screening_id_state = gr.State(value="")
                with gr.Row():
                    screening_start = gr.Button("Start screening", variant="primary")
                    screening_resume = gr.Button("Resume in-progress screening")
                gr.HTML(_stage(2, "Answer the question", "Submit each answer once. Your progress is saved."))
                screening_progress = gr.Markdown()
                screening_question = gr.Textbox(label="Current company screening question", interactive=False, lines=4, elem_classes=["question-box"])
                screening_answer = gr.Textbox(label="Your answer", lines=7, placeholder="Write your answer here, then select Submit screening answer.", elem_classes=["answer-box"])
                screening_submit = gr.Button("Submit screening answer", variant="primary")
                screening_message = gr.Markdown()
                screening_start.click(start_company_screening, [auth_session, screening_job_id],
                                      [screening_id_state, screening_progress, screening_question, screening_answer, screening_message])
                screening_resume.click(resume_company_screening, [auth_session, screening_job_id],
                                       [screening_id_state, screening_progress, screening_question, screening_answer, screening_message])
                screening_submit.click(submit_company_answer, [auth_session, screening_id_state, screening_answer],
                                       [screening_id_state, screening_progress, screening_question, screening_answer, screening_message])

            # ========================================================
            # RESUME ANALYZER
            # ========================================================

            with gr.Tab("Resume", id="resume") as tab_resume_analyzer:
                gr.HTML(_section("file", "Resume intelligence", "Upload once, review focused feedback, and carry your resume into job matching."))
                with gr.Row():
                    with gr.Column(scale=2):
                        resume_upload = gr.File(
                            label="Your resume · PDF", file_types=[".pdf"],
                            type="filepath", elem_classes=["upload-box"]
                        )
                        analyze_button = gr.Button("Analyze my resume", variant="primary", elem_classes=["primary-btn"])
                        gr.HTML('<div class="cf-tip"><b>What happens next?</b> Review your overview, identify your highest-priority edits, then compare your resume against open jobs.</div>')
                    with gr.Column(scale=3):
                        with gr.Tabs():
                            with gr.Tab("Overview"):
                                resume_overview = gr.Markdown("Upload a PDF and select **Analyze my resume** to begin.")
                            with gr.Tab("Strengths & experience"):
                                resume_strengths = gr.Markdown("Your demonstrated skills and experience will appear here.")
                            with gr.Tab("Priority improvements"):
                                resume_actions = gr.Markdown("Practical resume improvements and ATS suggestions will appear here.")
                            with gr.Tab("Full report"):
                                resume_output = gr.Markdown("The complete analysis will appear here.")
                analyze_button.click(
                    fn=authenticated(analyze_resume_sections),
                    inputs=[auth_session, session_interview, resume_upload],
                    outputs=[session_interview, resume_overview, resume_strengths, resume_actions, resume_output],
                    show_progress="full",
                )

            with gr.Tab("Job match") as tab_job_matcher:
                gr.HTML(_section("target", "Job matching workspace", "Use the same resume to compare a job description or explore active CareerFlow openings."))
                gr.HTML(_stage(1, "Compare with a specific role", "Paste a job description to see how your resume lines up."))
                with gr.Row():
                    with gr.Column(scale=2):
                        job_resume = gr.File(label="Resume · PDF", file_types=[".pdf"], type="filepath", elem_classes=["upload-box"])
                        use_analyzed_resume = gr.Button("Use resume from Resume Analyzer", variant="secondary")
                        job_description = gr.Textbox(label="Target job description", placeholder="Paste the complete job description...", lines=9)
                        match_button = gr.Button("Compare with this role", variant="primary", elem_classes=["primary-btn"])
                    with gr.Column(scale=3):
                        gr.Markdown("#### Your role comparison")
                        job_output = gr.Markdown("Upload or reuse your resume, paste a job description, and select **Compare with this role**.")
                gr.HTML(_stage(2, "Discover open opportunities", "Explore open jobs published on CareerFlow. Keyword coverage is an estimate, not a hiring prediction."))
                with gr.Row():
                    recommend_resume = gr.File(label="Resume for open-job discovery · PDF", file_types=[".pdf"], type="filepath", elem_classes=["upload-box"])
                    with gr.Column():
                        use_resume_for_discovery = gr.Button("Use resume from Resume Analyzer", variant="secondary")
                        recommend_button = gr.Button("Find matching open jobs", variant="primary")
                        gr.Markdown("Openings are sourced from the platform's Firestore jobs, not external job boards.")
                recommend_summary = gr.Markdown()
                recommend_table = gr.HTML()
                gr.HTML(_stage(3, "Review a role and take action", "Inspect keyword gaps, then apply directly."))
                recommended_job_choice = gr.Dropdown(label="Recommended job", choices=[], interactive=True)
                with gr.Row():
                    gap_button = gr.Button("View skill gaps")
                    quick_apply_button = gr.Button("Apply to selected job", variant="primary")
                skill_gap_output = gr.Markdown()
                quick_apply_status = gr.Markdown()
                use_analyzed_resume.click(
                    fn=lambda path: gr.update(value=path) if path else gr.update(),
                    inputs=[resume_upload], outputs=[job_resume],
                )
                use_resume_for_discovery.click(
                    fn=lambda path: gr.update(value=path) if path else gr.update(),
                    inputs=[resume_upload], outputs=[recommend_resume],
                )
                recommend_button.click(
                    fn=recommend_open_jobs, inputs=[auth_session, recommend_resume],
                    outputs=[recommend_summary, recommend_table, recommended_job_choice, skill_gap_output],
                    show_progress="full",
                )
                gap_button.click(
                    fn=selected_job_skill_gap, inputs=[auth_session, recommend_resume, recommended_job_choice],
                    outputs=[skill_gap_output],
                )
                recommended_job_choice.change(
                    fn=selected_job_skill_gap, inputs=[auth_session, recommend_resume, recommended_job_choice],
                    outputs=[skill_gap_output],
                )
                quick_apply_button.click(
                    fn=apply_recommended_job, inputs=[auth_session, recommended_job_choice],
                    outputs=[quick_apply_status], show_progress="full",
                )
                match_button.click(
                    fn=authenticated(match_job),
                    inputs=[auth_session, session_interview, job_resume, job_description],
                    outputs=[session_interview, job_output],
                    show_progress="full",
                )

            # ========================================================
            # INTERVIEW AGENT
            # ========================================================

            with gr.Tab("Interview") as tab_interview_agent:
                gr.HTML(_section("mic", "AI interview coach", "Questions are built from your resume and the role, then scored with STAR-style feedback. Answer by typing or by voice."))

                gr.HTML(_stage(1, "Set up your interview", "Upload your resume and choose the round you want to practise."))
                with gr.Row():
                    with gr.Column(scale=2):
                        interview_resume = gr.File(
                            label="Resume · PDF",
                            file_types=[".pdf"],
                            type="filepath",
                            elem_classes=["upload-box"]
                        )
                    with gr.Column(scale=3):
                        job_description_interview = gr.Textbox(
                            label="Job description (optional)",
                            placeholder="Paste the job description here to make the interview job-specific...",
                            info="Paste a posting for role-specific questions. Leave empty to use your resume only.",
                            lines=8
                        )

                with gr.Row(elem_classes=["cf-card"]):
                    interview_type = gr.Dropdown(
                        choices=[
                            "Technical",
                            "HR",
                            "Behavioral",
                            "HR / Behavioral",
                            "Project Based",
                            "Mixed"
                        ],
                        value="Technical",
                        label="Interview type",
                        info="Which round to simulate."
                    )

                    difficulty = gr.Dropdown(
                        choices=[
                            "Easy",
                            "Medium",
                            "Hard"
                        ],
                        value="Medium",
                        label="Difficulty",
                        info="Easy is a warm-up; Hard is probing."
                    )

                    number_of_questions = gr.Slider(
                        minimum=3,
                        maximum=15,
                        value=5,
                        step=1,
                        label="Number of questions",
                        info="Between 3 and 15."
                    )

                gr.Markdown(
                    """
                    **Choose between 3 and 15 questions for your interview.**
                    """
                )

                with gr.Row():
                    start_button = gr.Button(
                        "Start Interview",
                        variant="primary",
                        elem_classes=["primary-btn"]
                    )
                    reset_button = gr.Button(
                        "Reset Interview",
                        elem_classes=["secondary-btn", "reset-btn"]
                    )

                progress = gr.Markdown(
                    "Upload your resume, choose your settings and click Start Interview.",
                    elem_classes=["cf-progress"]
                )

                gr.HTML(_stage(2, "Answer the question", "Type your answer, or record it and transcribe it first. Aim for a clear situation, action and result."))
                question = gr.Textbox(
                    label="Current question",
                    lines=4,
                    interactive=False,
                    elem_classes=["question-box"]
                )

                with gr.Row():
                    with gr.Column(scale=3):
                        answer = gr.Textbox(
                            label="Your answer",
                            placeholder="Type your answer here or record your answer on the right...",
                            lines=11,
                            elem_classes=["answer-box"]
                        )
                        submit_button = gr.Button(
                            "Submit Answer",
                            variant="primary",
                            elem_classes=["primary-btn"]
                        )
                    with gr.Column(scale=2, elem_classes=["cf-card"]):
                        gr.Markdown(
                            "### Voice answer (optional)\nRecord and transcribe before submitting to see approximate pace and filler-word feedback."
                        )
                        audio_input = gr.Audio(
                            sources=["microphone"],
                            type="numpy",
                            label="Record your answer"
                        )
                        transcribe_button = gr.Button(
                            "Transcribe voice answer",
                            variant="secondary",
                            elem_classes=["secondary-btn"]
                        )
                        transcribe_status = gr.Markdown()

                gr.HTML(_stage(3, "Review your results", "Feedback appears after each answer; the full report unlocks when you finish."))
                feedback = gr.Markdown(
                    label="Interview Feedback",
                    elem_classes=["cf-result"]
                )

                final_report_output = gr.Markdown(elem_classes=["cf-result"])

                with gr.Row():
                    with gr.Column(scale=3):
                        dashboard = gr.Markdown(
                            label="Interview performance",
                            elem_classes=["cf-dashboard"]
                        )
                    with gr.Column(scale=2):
                        score_chart = gr.Plot(
                            label="Score by question",
                            elem_classes=["cf-card"]
                        )

                with gr.Row():
                    with gr.Column(scale=1):
                        download_report_button = gr.Button(
                            "Generate PDF Report",
                            variant="secondary",
                            elem_classes=["secondary-btn"]
                        )
                    with gr.Column(scale=2):
                        report_file = gr.File(
                            label="Interview report",
                            interactive=False
                        )

                # ----------------------------------------------------
                # PREVIOUS INTERVIEWS — FIRESTORE HISTORY
                # ----------------------------------------------------
                gr.HTML(_stage(4, "Previous interviews", "Review completed interviews and see how your answers have improved over time."))
                with gr.Row():
                    history_refresh_button = gr.Button("Refresh Interview History", variant="secondary")
                history_status = gr.Markdown("Select **Refresh Interview History** to load your saved sessions.")
                history_selection = gr.Dropdown(
                    label="Completed interviews (most recent first)",
                    choices=[], value=None, interactive=True
                )
                history_details = gr.Markdown("Select an interview to view its questions, answers, scores and feedback.", elem_classes=["cf-result"])
                history_refresh_button.click(
                    fn=interview_history_choices,
                    inputs=[auth_session],
                    outputs=[history_selection, history_status],
                )
                history_selection.change(
                    fn=interview_history_detail,
                    inputs=[auth_session, history_selection],
                    outputs=[history_details],
                )

                # ====================================================
                # START INTERVIEW EVENT
                # ====================================================

                start_button.click(
                    fn=authenticated(start_interview),
                    inputs=[auth_session, session_interview,
                        interview_resume,
                        job_description_interview,
                        interview_type,
                        difficulty,
                        number_of_questions
                    ],
                    outputs=[session_interview,
                        progress,
                        question,
                        feedback
                    ]
                )

                start_button.click(
                    fn=lambda: ("", None, None, ""),
                    outputs=[dashboard, score_chart, report_file, final_report_output]
                )

                # ====================================================
                # TRANSCRIBE VOICE ANSWER
                # ====================================================

                transcribe_button.click(
                    fn=authenticated(transcribe_audio),
                    inputs=[auth_session, session_interview, audio_input],
                    outputs=[session_interview, answer],
                    show_progress="full"
                )

                # ====================================================
                # SUBMIT ANSWER EVENT
                # ====================================================

                submit_event = submit_button.click(
                    fn=authenticated(submit_interview_answer),
                    inputs=[auth_session, session_interview, answer],
                    outputs=[session_interview,
                        feedback,
                        question,
                        answer,
                        progress,
                        dashboard,
                        score_chart,
                        final_report_output
                    ]
                )

                # Refresh history after answer processing; completed interviews
                # are saved in submit_interview_answer before this runs.
                submit_event.then(
                    fn=interview_history_choices,
                    inputs=[auth_session],
                    outputs=[history_selection, history_status],
                )

                # ====================================================
                # GENERATE PDF REPORT EVENT
                # ====================================================

                download_report_button.click(
                    fn=authenticated(generate_pdf_report),
                    inputs=[auth_session, session_interview],
                    outputs=[session_interview, report_file]
                )

                # ====================================================
                # RESET EVENT
                # ====================================================

                reset_button.click(
                    fn=authenticated(reset_interview),
                    inputs=[auth_session, session_interview],
                    outputs=[session_interview,
                        progress,
                        question,
                        answer,
                        feedback,
                        dashboard,
                        score_chart,
                        job_description_interview,
                        final_report_output
                    ]
                )

        gr.Markdown(
            """
            <div class="footer-note">
                Resume text and answers are processed by Groq; results are stored in Firebase.
                &nbsp;•&nbsp; Built with Gradio, Groq & Whisper
            </div>
            """,
            elem_classes=["footer-note"]
        )

    resend_verification_button.click(
        show_auth_errors(resend_verification, 1), [verification_email, verification_password],
        [verification_message], queue=False
    )
    auth_outputs = [auth_session, session_interview, auth_panel, app_panel,
                    recruiter_panel, signed_in_message, signup_status]
    login_button.click(show_auth_errors(sign_in, 7), [login_email, login_password],
        auth_outputs, show_progress_on=[signup_status], queue=False).then(
        remember_login, [auth_session], [saved_login], queue=False)
    demo.load(restore_login, [saved_login], auth_outputs).then(
        remember_login, [auth_session], [saved_login])
    # Only the Log Out buttons forget the saved login.
    for button in (logout_button, recruiter_logout):
        button.click(lambda: None, None, [saved_login], queue=False)
    signup_button.click(show_auth_errors(sign_up, 7), [signup_name, signup_email, signup_password, signup_confirm],
        auth_outputs, show_progress_on=[signup_status], queue=False)
    recruiter_logout.click(log_out, [],
        [auth_session, session_interview, auth_panel, app_panel, recruiter_panel, signed_in_message], queue=False)
    logout_button.click(log_out, [],
        [auth_session, session_interview, auth_panel, app_panel, recruiter_panel, signed_in_message], queue=False)

# Button, field and tab polish (same colours as above)
CSS += """
.gradio-container button.primary,.gradio-container button.secondary,.gradio-container button.stop{
  border-radius:10px!important;min-height:46px;padding:10px 22px!important;font-weight:700!important;cursor:pointer;
  transition:background-color .15s,border-color .15s,box-shadow .15s,transform .1s}
.gradio-container button.primary{box-shadow:0 2px 0 var(--gold),0 6px 14px rgba(11,46,42,.18)!important}
.gradio-container button.primary:hover{transform:translateY(-1px);box-shadow:0 3px 0 var(--gold),0 10px 20px rgba(11,46,42,.24)!important}
.gradio-container button.secondary{border:1.5px solid var(--deep2)!important;color:var(--deep)!important}
.gradio-container button.secondary:hover{background:#e6eeeb!important}
.gradio-container button.stop:hover{border-color:#8f2a22!important;color:#8f2a22!important;background:#fbe5e3!important}
.gradio-container button.primary:active,.gradio-container button.secondary:active,.gradio-container button.stop:active{transform:translateY(1px);box-shadow:none!important}
.gradio-container button:disabled{opacity:.55;cursor:not-allowed;transform:none}
.gradio-container .cf-appbar>button{min-height:38px;border:1px solid rgba(200,164,93,.7)!important;color:#fff!important;background:transparent!important;box-shadow:none!important}
.gradio-container .cf-appbar>button:hover{background:rgba(255,255,255,.12)!important}
.gradio-container input:not([type='range']):not([type='checkbox']):not([type='radio']),.gradio-container textarea{border-radius:10px!important}
.cf-workspace-tabs [role='tab']{border-radius:10px 10px 0 0!important;transition:background-color .15s}
.cf-workspace-tabs [role='tab']:hover,.cf-workspace-tabs [role='tab'][aria-selected='true']{background:#e6eeeb!important}
.cf-card,.cf-empty,.cf-hero,.cf-appbar{border-radius:14px!important}
@media (prefers-reduced-motion:reduce){.gradio-container button{transition:none;transform:none!important}}
"""

if __name__ == "__main__":
    if not FIREBASE_WEB_API_KEY:
        print("WARNING: Set FIREBASE_WEB_API_KEY to your Firebase project's Web API key.")
    demo.launch(
        server_name="0.0.0.0" if os.getenv("PORT") else "127.0.0.1",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True, css=CSS, theme=gr.themes.Base(),
        inbrowser=not os.getenv("PORT"),
    )