from sqlalchemy.orm import Session
from . import models, schemas
from .auth import get_password_hash
import secrets
import json
from datetime import datetime
from typing import Optional

# --- Accounts ---
def get_account_by_email(db: Session, email: str):
    return db.query(models.AccountDB).filter(models.AccountDB.email == email).first()

def create_account(db: Session, account: schemas.AccountCreate):
    hashed_password = get_password_hash(account.password)
    db_account = models.AccountDB(email=account.email, hashed_password=hashed_password)
    db.add(db_account)
    db.commit()
    db.refresh(db_account)
    return db_account

# --- Profiles ---
def get_user_profile(db: Session, user_id: int, account_id: int):
    return db.query(models.UserProfileDB).filter(
        models.UserProfileDB.id == user_id, 
        models.UserProfileDB.account_id == account_id
    ).first()

def get_profiles(db: Session, account_id: int):
    return db.query(models.UserProfileDB).filter(models.UserProfileDB.account_id == account_id).all()

def create_user_profile(db: Session, profile: schemas.UserProfileCreate, account_id: int):
    db_profile = models.UserProfileDB(**profile.model_dump(), account_id=account_id)
    db.add(db_profile)
    db.commit()
    db.refresh(db_profile)
    return db_profile

def update_user_profile(db: Session, user_id: int, account_id: int, profile: schemas.UserProfileUpdate):
    db_profile = get_user_profile(db, user_id, account_id)
    if db_profile:
        update_data = profile.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(db_profile, key, value)
        db.commit()
        db.refresh(db_profile)
    return db_profile

def delete_user_profile(db: Session, user_id: int, account_id: int):
    db_profile = get_user_profile(db, user_id, account_id)
    if db_profile:
        db.delete(db_profile)
        db.commit()
        return True
    return False

#--get/create google acc--
def get_or_create_google_account(db: Session, email: str) -> models.AccountDB:
    account = get_account_by_email(db, email=email)
    if not account:
        random_password = secrets.token_urlsafe(32)
        hashed_password = get_password_hash(random_password)
        account = models.AccountDB(email=email, hashed_password=hashed_password)
        db.add(account)
        db.commit()
        db.refresh(account)
    return account

# --- Triage History ---
def save_triage_history(
    db: Session,
    account_id: int,
    profile_id: Optional[int],
    req,
    result: dict
) -> models.TriageHistoryDB:
    profile = None
    patient_name = "Patient"
    patient_profile_dict = None

    if profile_id:
        profile = db.query(models.UserProfileDB).filter(
            models.UserProfileDB.id == profile_id,
            models.UserProfileDB.account_id == account_id
        ).first()

    if profile:
        patient_name = profile.full_name or "Patient"
        patient_profile_dict = {
            "id": profile.id,
            "full_name": profile.full_name,
            "age": profile.age,
            "gender": profile.gender,
            "blood_type": profile.blood_type,
            "drug_allergies": profile.drug_allergies,
            "food_allergies": profile.food_allergies,
            "environmental_allergies": profile.environmental_allergies,
            "chronic_conditions": profile.chronic_conditions,
        }
    else:
        account = db.query(models.AccountDB).filter(models.AccountDB.id == account_id).first()
        if account:
            patient_name = account.email.split('@')[0]

    now = datetime.now()
    created_date = now.strftime("%d %b %Y")
    created_time = now.strftime("%I:%M %p")

    mts_level = int(result.get("mts_level", 3))
    mts_zone_name = str(result.get("mts_zone_name", "Yellow Zone"))
    top_diseases = result.get("top_diseases", [])
    top_disease = top_diseases[0].get("disease") if top_diseases and isinstance(top_diseases[0], dict) else None

    # Embed patient_profile directly into report if not already present
    clean_result = dict(result)
    if patient_profile_dict:
        clean_result["patient_profile"] = patient_profile_dict

    history_entry = models.TriageHistoryDB(
        account_id=account_id,
        user_profile_id=profile.id if profile else None,
        patient_name=patient_name,
        chief_complaint=req.symptoms.chief_complaint,
        mts_level=mts_level,
        mts_zone_name=mts_zone_name,
        top_disease=top_disease,
        created_at=now,
        created_date=created_date,
        created_time=created_time,
        report_data_json=json.dumps(clean_result),
        patient_profile_json=json.dumps(patient_profile_dict) if patient_profile_dict else None
    )

    db.add(history_entry)
    db.commit()
    db.refresh(history_entry)
    return history_entry

def get_triage_histories(db: Session, account_id: int, limit: int = 10):
    histories = db.query(models.TriageHistoryDB).filter(
        models.TriageHistoryDB.account_id == account_id
    ).order_by(models.TriageHistoryDB.created_at.desc()).limit(limit).all()

    items = []
    for h in histories:
        report_data = None
        if h.report_data_json:
            try:
                report_data = json.loads(h.report_data_json)
            except Exception:
                report_data = None

        patient_profile = None
        if h.patient_profile_json:
            try:
                patient_profile = json.loads(h.patient_profile_json)
            except Exception:
                patient_profile = None

        items.append({
            "id": h.id,
            "patient_name": h.patient_name,
            "chief_complaint": h.chief_complaint,
            "mts_level": h.mts_level,
            "mts_zone_name": h.mts_zone_name,
            "top_disease": h.top_disease,
            "created_date": h.created_date,
            "created_time": h.created_time,
            "report_data": report_data,
            "patient_profile": patient_profile,
        })
    return items

def get_triage_history_by_id(db: Session, history_id: int, account_id: int):
    h = db.query(models.TriageHistoryDB).filter(
        models.TriageHistoryDB.id == history_id,
        models.TriageHistoryDB.account_id == account_id
    ).first()
    if not h:
        return None

    report_data = None
    if h.report_data_json:
        try:
            report_data = json.loads(h.report_data_json)
        except Exception:
            report_data = None

    patient_profile = None
    if h.patient_profile_json:
        try:
            patient_profile = json.loads(h.patient_profile_json)
        except Exception:
            patient_profile = None

    return {
        "id": h.id,
        "patient_name": h.patient_name,
        "chief_complaint": h.chief_complaint,
        "mts_level": h.mts_level,
        "mts_zone_name": h.mts_zone_name,
        "top_disease": h.top_disease,
        "created_date": h.created_date,
        "created_time": h.created_time,
        "report_data": report_data,
        "patient_profile": patient_profile,
    }
