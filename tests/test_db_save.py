import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from database import models, schemas, crud
from database.database import SessionLocal

db = SessionLocal()

# Mock Account
account_id = 1

data = {
    "full_name": "Slider Test",
    "date_of_birth": "01/01/2000",
    "age": 25,
    "gender": "Male",
    "weight_kg": "70",
    "height_cm": "170",
    "blood_type": "O+",
    "ethnicity": "Asian",
    "contact_number": "123456789",
    "emergency_contact_name": "Wife",
    "emergency_contact_relationship": "Spouse",
    "emergency_contact_number": "987654321",
    "drug_allergies": "None",
    "food_allergies": "None",
    "environmental_allergies": "None",
    "smoking_frequency": "Occasional",
    "alcohol_consumption": "Frequent",
    "exercise_habit": "Moderate",
    "sleep_quality": "Average",
    "stress_level": "High",
    "chronic_conditions": "Asthma, Diabetes",
    "past_surgeries": "Appendectomy (2020)",
    "current_medications": "Inhaler",
    "family_history": "Heart disease"
}

profile = schemas.UserProfileCreate(**data)
db_profile = crud.create_user_profile(db, profile, account_id)
print("Saved ID:", db_profile.id)
print("Smoking:", db_profile.smoking_frequency)
print("Chronic:", db_profile.chronic_conditions)
print("Surgeries:", db_profile.past_surgeries)
