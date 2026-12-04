import requests

base_url = "http://127.0.0.1:8000"

print("--- Testing Registration ---")
reg_data = {"email": "test@clinic.com", "password": "shortpassword"}
try:
    r_reg = requests.post(f"{base_url}/register", json=reg_data)
    print("Register Status:", r_reg.status_code)
    print("Register Response:", r_reg.text)
except Exception as e:
    print("Exception:", e)
