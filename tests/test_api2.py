import requests
import json
import sqlite3

# Login first
login_url = "http://127.0.0.1:8000/token"
login_data = {"username": "test@test.com", "password": "password123"}
r = requests.post(login_url, data=login_data)
token = r.json().get("access_token")

# Create Profile
url = "http://127.0.0.1:8000/profiles"
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
data = {
    "full_name": "API Test",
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
    "smoking_frequency": "Frequent",
    "alcohol_consumption": "Frequent",
    "exercise_habit": "Sedentary",
    "sleep_quality": "Poor",
    "stress_level": "High",
    "chronic_conditions": "Asthma, Diabetes",
    "past_surgeries": "Appendectomy (2020)",
    "current_medications": "Inhaler",
    "family_history": "Heart disease"
}

r = requests.post(url, headers=headers, json=data)
print("CREATE Response:", r.status_code, r.text)

# Check DB
import os
db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'triagecare.db'))
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute("SELECT smoking_frequency, past_surgeries FROM user_profiles WHERE full_name='API Test'")
row = cursor.fetchone()
print("DB Data:", row)
