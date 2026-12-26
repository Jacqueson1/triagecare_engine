from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
from typing import List, Optional, cast
import os
from dotenv import load_dotenv
import asyncio

load_dotenv()  # Reads GEMINI_API_KEY (and others) from .env

from pipeline.triage_pipeline import TriageOrchestrator
from models.xgboost_classifier import DiseaseClassifier
from models.symptom_mapper import SymptomMapper
from models.rules_engine import MTSEngine
from data.dataset_loader import DatasetLoader

from database import models, schemas, crud
from database.database import engine, get_db
from database.auth import create_access_token, verify_password, get_current_user, get_current_user_optional
from sqlalchemy.orm import Session

from services.translator import translate_to_clinical_english, get_quota_status

import httpx
import json

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

app = FastAPI(title="TriageCare AI Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
orchestrator = None

@app.on_event("startup")
async def startup_event():
    global orchestrator
    
    # Create database tables
    print("Initializing Database...")
    models.Base.metadata.create_all(bind=engine)
    
    print("Loading models and feature columns...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, 'data', 'Final_Augmented_dataset_Diseases_and_Symptoms.csv')
    if not os.path.exists(dataset_path):
        dataset_path = r'C:\Users\HP\Desktop\TRIAGECARE ASSETS\Final_Augmented_dataset_Diseases_and_Symptoms.csv'
        
    loader = DatasetLoader(dataset_path)
    X, _ = loader.load_and_preprocess()
    
    classifier = DiseaseClassifier()
    model_path = os.path.join(base_dir, 'saved_models', 'xgboost_model.json')
    encoder_path = os.path.join(base_dir, 'saved_models', 'label_encoder.pkl')
    classifier.load_model(model_path, encoder_path)
    
    mapper = SymptomMapper(dataset_feature_columns=X.columns.tolist())
    rules_engine = MTSEngine()
    
    orchestrator = TriageOrchestrator(classifier, mapper, rules_engine)
    print("TriageOrchestrator is ready!")

@app.get("/")
def root():
    return {
        "service": "TriageCare AI Engine",
        "status": "online",
        "ai_ready": orchestrator is not None
    }

@app.get("/health")
def health_check():
    return {
        "status": "ready" if orchestrator is not None else "initializing",
        "ai_ready": orchestrator is not None
    }

class SymptomData(BaseModel):
    chief_complaint: str
    quick_symptoms: List[str]

class VitalsData(BaseModel):
    oxygen_saturation: str = "100"
    heart_rate: str = "80"
    respiratory_rate: str = "16"
    temperature: str = "37.0"
    blood_pressure: str = "120/80"
    level_of_consciousness: str = "Alert"

class MedicalHistory(BaseModel):
    chronic_conditions: List[str] = ["None"]
    age: int = 30
    gender: str = "Female"

class TriageRequest(BaseModel):
    profile_id: Optional[int] = None
    symptoms: SymptomData
    vitals: VitalsData
    medical_history: MedicalHistory
    language: str = "en"

async def call_gemini(prompt: str) -> dict:
    """Calls Gemini, retrying the same model up to 3 times."""
    for attempt in range(1, 4):
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.post(
                    GEMINI_URL,
                    headers={"x-goog-api-key": os.getenv("GEMINI_API_KEY", "")},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseMimeType": "application/json"}
                    }
                )
            response.raise_for_status()
            return json.loads(response.json()["candidates"][0]["content"]["parts"][0]["text"])
        except Exception as e:
            print(f"Gemini error (attempt {attempt}/3): {e!r}")
            if attempt == 3 or (isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429):
                raise
            await asyncio.sleep(2)
    raise RuntimeError("Gemini call failed after 3 attempts")

@app.post("/triage")
async def process_triage(
    req: TriageRequest,
    db: Session = Depends(get_db),
    current_user: Optional[models.AccountDB] = Depends(get_current_user_optional)
):
    if orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Triage AI engine is still initializing models. Please retry in 5 seconds."
        )

    lang_code = "ms" if (req.language or "en").lower() == "ms" else "en"
    target_lang = "Bahasa Melayu (Malay)" if lang_code == "ms" else "English"

    # --- Multilingual Translation ---
    # Translate the chief complaint to clinical English before feeding it into
    # ClinicalBERT / XGBoost. If GEMINI_API_KEY is not set or the call fails,
    # the original text is passed through unchanged.
    translation_info = await translate_to_clinical_english(req.symptoms.chief_complaint)
    clinical_complaint = translation_info["translated_text"]

    symptom_dict = {
        'chief_complaint': clinical_complaint,   # always English at this point
        'quick_symptoms': req.symptoms.quick_symptoms
    }

    vitals_dict = {
        'Oxygen Saturation (%)': req.vitals.oxygen_saturation,
        'Heart Rate (BPM)': req.vitals.heart_rate,
        'Respiratory Rate': req.vitals.respiratory_rate,
        'Temperature (°C)': req.vitals.temperature,
        'Blood Pressure (mmHg)': req.vitals.blood_pressure,
        'Level of Consciousness': req.vitals.level_of_consciousness,
    }

    history_dict = {
        'Chronic Conditions': req.medical_history.chronic_conditions,
        'Age': req.medical_history.age,
        'gender': req.medical_history.gender
    }

    result = orchestrator.process_triage(symptom_dict, vitals_dict, history_dict)

    top_diseases = result.get('top_diseases', [])

    # --- Gemini localisation (disease layman name & early treatment ONLY) ---
    # MTS zone names, recommended healthcare, headings, and disclaimers are
    # hardcoded in Flutter (MedicalLabels / AppLocale).
    top_disease_names = [
        d.get("name") or d.get("disease", "") if isinstance(d, dict) else str(d)
        for d in top_diseases
    ]
    mts_level = result.get('mts_level')

    prompt = f"""
You are a medical triage assistant in Malaysia.
Patient Chief Complaint: "{clinical_complaint}"
Predicted Diseases (from ML model): {top_disease_names}
MTS Level: {mts_level}
Target Language: {target_lang} ({lang_code})

Instructions:
1. Respond ENTIRELY in {target_lang}.
2. For each predicted disease, provide a clear, patient-friendly layman term ("layman_name") in {target_lang}.
3. Provide concise, safe early treatment suggestions (no prescription medications or dosages) for each disease in {target_lang}.
4. Do NOT translate or return UI labels, disclaimers, MTS zone names, or hospital/clinic names.

Return strict JSON:
{{
  "layman_diseases": [
    {{"disease": "<original>", "layman_name": "<patient-friendly term in {target_lang}>"}}
  ],
  "early_treatment_suggestions": [
    {{"disease": "<original> (<layman_name>)", "suggestion": "<advice in {target_lang}>"}}
  ]
}}
"""
    gemini_json = {}
    try:
        gemini_json = await call_gemini(prompt)

        layman_map = {
            str(item.get("disease", "")).strip().lower(): item.get("layman_name", "")
            for item in gemini_json.get("layman_diseases", [])
            if isinstance(item, dict) and item.get("disease")
        }
        for d in top_diseases:
            if isinstance(d, dict):
                key = str(d.get("disease") or d.get("name", "")).strip().lower()
                d["layman_name"] = layman_map.get(key) or d.get("disease", "")
    except Exception as e:
        print(f"Gemini error: {e!r}")

    result['early_treatment_suggestions'] = (
        gemini_json.get("early_treatment_suggestions")
        or await get_early_treatment_suggestions(top_diseases, lang_code)
    )

    result["language"] = lang_code

    # Attach translation metadata so the frontend can show what was translated
    result['translation'] = {
        "original_complaint":  translation_info["original_text"],
        "clinical_complaint":  translation_info["translated_text"],
        "detected_language":   translation_info["detected_language"],
        "was_translated":      translation_info["was_translated"],
        "quota":               get_quota_status()
    }

    # Auto-save triage session if user is logged in
    if current_user:
        try:
            saved_entry = crud.save_triage_history(
                db=db,
                account_id=cast(int, current_user.id),
                profile_id=req.profile_id,
                req=req,
                result=result
            )
            result['session_id'] = saved_entry.id
        except Exception as e:
            print(f"Error auto-saving triage session: {e}")

    return result

@app.get("/triage/quota")
def get_triage_quota():
    """
    Returns current Gemini API quota usage (used today, remaining, limit, rate-limit status).
    Used by the frontend to render the quota meter bar.
    """
    return get_quota_status()

@app.get("/triage/history")
def get_triage_history(
    limit: int = 10,
    current_user: models.AccountDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    return crud.get_triage_histories(db=db, account_id=cast(int, current_user.id), limit=limit)

@app.get("/triage/history/{history_id}")
def get_triage_history_detail(
    history_id: int,
    current_user: models.AccountDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    item = crud.get_triage_history_by_id(db=db, history_id=history_id, account_id=cast(int, current_user.id))
    if not item:
        raise HTTPException(status_code=404, detail="Triage history record not found")
    return item


# --- Auth Endpoints ---

@app.post("/register", response_model=schemas.AccountResponse)
def register(account: schemas.AccountCreate, db: Session = Depends(get_db)):
    db_account = crud.get_account_by_email(db, email=account.email)
    if db_account:
        raise HTTPException(status_code=400, detail="Email already registered")
    return crud.create_account(db=db, account=account)

@app.post("/login", response_model=schemas.Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    account = crud.get_account_by_email(db, email=form_data.username)
    if not account or not verify_password(form_data.password, account.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": account.email})
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/auth/google", response_model=schemas.Token)
async def google_auth(request: schemas.GoogleAuthRequest, db: Session = Depends(get_db)):
    token = request.resolved_token
    if not token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing Google token"
        )
    # 1. Verify token with Google's userinfo endpoint (supports OAuth2 access tokens)
    async with httpx.AsyncClient() as client:
        response = await client.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {token}"}
        )
        # Fallback to tokeninfo if an ID token was supplied instead of an access token
        if response.status_code != 200:
            response = await client.get(
                f"https://oauth2.googleapis.com/tokeninfo?id_token={token}"
            )
            
    if response.status_code != 200:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Google token"
        )
    google_data = response.json()
    email = google_data.get("email")
    if not email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google account did not return a valid email"
        )
    # 2. Find existing account or auto-create a new one
    account = crud.get_or_create_google_account(db, email=email)
    # 3. Generate your standard JWT session token
    access_token = create_access_token(data={"sub": account.email})
    return {"access_token": access_token, "token_type": "bearer"}

# --- Profile Endpoints (Secured) ---

@app.get("/profiles", response_model=List[schemas.UserProfileResponse])
def get_profiles(db: Session = Depends(get_db), current_user: models.AccountDB = Depends(get_current_user)):
    profiles = crud.get_profiles(db, account_id=cast(int, current_user.id))
    return profiles

@app.post("/profiles", response_model=schemas.UserProfileResponse)
def create_profile(profile: schemas.UserProfileCreate, db: Session = Depends(get_db), current_user: models.AccountDB = Depends(get_current_user)):
    return crud.create_user_profile(db=db, profile=profile, account_id=cast(int, current_user.id))

@app.put("/profiles/{user_id}", response_model=schemas.UserProfileResponse)
def update_profile(user_id: int, profile: schemas.UserProfileUpdate, db: Session = Depends(get_db), current_user: models.AccountDB = Depends(get_current_user)):
    updated_profile = crud.update_user_profile(db=db, user_id=user_id, account_id=cast(int, current_user.id), profile=profile)
    if not updated_profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return updated_profile

@app.delete("/profiles/{user_id}")
def delete_profile(user_id: int, db: Session = Depends(get_db), current_user: models.AccountDB = Depends(get_current_user)):
    success = crud.delete_user_profile(db=db, user_id=user_id, account_id=cast(int, current_user.id))
    if not success:
        raise HTTPException(status_code=404, detail="Profile not found or access denied")
    return {"status": "success"}

# --- Early Treatment Suggestion (Ollama Fallback) ---
async def get_early_treatment_suggestions(top_diseases: list, language: str = "en") -> list:
    """
    Calls local Ollama (Qwen 2.5 7B) to generate plain-language early 
    treatment suggestions for the top 3 predicted diseases.
    """
    lang_code = "ms" if (language or "en").lower() == "ms" else "en"

    # Extract only disease names
    disease_names = []
    for d in top_diseases:
        if isinstance(d, dict):
            disease_names.append(d.get("name") or d.get("disease", ""))
        else:
            disease_names.append(str(d))

    fallback_text = (
        "Sila jumpa doktor di klinik terdekat untuk penilaian lanjut."
        if lang_code == "ms"
        else "Consult a physician at your nearest clinic for specific evaluation."
    )
    fallback_suggestions = [
        {"disease": name, "suggestion": fallback_text}
        for name in disease_names
    ]

    prompt = f"""
You are a medical triage assistant. For each of these potential conditions: {', '.join(disease_names)}.
Provide simple, safe early care or next steps for each condition.
Strict Rules:
1. Focus only on the condition name and safe early supportive actions or monitoring.
2. If the condition requires clinic evaluation or the patient lacks appropriate diagnostic equipment, clearly tell them to visit a doctor or clinic.
3. ABSOLUTELY NO prescription medications or dosage recommendations. Mention only general supportive measures (e.g., rest, hydration, monitoring symptoms).
4. Use plain, simple language at a 6th-grade reading level.
5. Keep each suggestion concise (2-3 sentences per condition).
6. Write every suggestion in {"Bahasa Melayu" if lang_code == "ms" else "English"}.
Output format: Return ONLY a JSON object with a "suggestions" array like this:
{{
  "suggestions": [
    {{"disease": "Condition Name", "suggestion": "Simple advice here."}}
  ]
}}
"""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "format": "json",
                    "stream": False,
                    "options": {
                        "temperature": 0.2
                    }
                }
            )
        if response.status_code != 200:
            return fallback_suggestions
        data = response.json()
        content = data.get("message", {}).get("content", "").strip()
        parsed = json.loads(content)
        # Handle either {"suggestions": [...]} or a direct [...]
        if isinstance(parsed, dict) and "suggestions" in parsed:
            return parsed["suggestions"]
        elif isinstance(parsed, list):
            return parsed
        return fallback_suggestions
    except Exception as e:
        # Graceful fallback if Ollama isn't started or timed out
        print(f"Ollama error: {e!r}")
        return fallback_suggestions