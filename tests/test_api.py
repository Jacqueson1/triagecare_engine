import requests
import sqlite3
import pandas as pd

# Let's insert a dummy user directly using the API
data = {
    "full_name": "Test User",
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
    "exercise_habit": "Sedentary",
    "sleep_quality": "Poor",
    "stress_level": "High",
    "chronic_conditions": "Asthma, Diabetes",
    "past_surgeries": "Appendectomy (2020)",
    "current_medications": "Inhaler",
    "family_history": "Heart disease"
}

# The endpoint might need a token
# We can bypass and just check DB schemas
import os
db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'triagecare.db'))
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute("PRAGMA table_info(user_profiles)")
columns = cursor.fetchall()
for c in columns:
    print(c)
