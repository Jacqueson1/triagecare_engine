import requests
import time

base_url = "http://127.0.0.1:8000"

print("\n--- 1. Testing Registration ---")
test_email = f"test.user.{int(time.time())}@clinic.com"
reg_data = {"email": test_email, "password": "securepassword123"}
r_reg = requests.post(f"{base_url}/register", json=reg_data)
print("Register Status:", r_reg.status_code)
print("Register Response:", r_reg.json())

print("\n--- 2. Testing Login ---")
login_data = {"username": test_email, "password": "securepassword123"}
r_login = requests.post(f"{base_url}/login", data=login_data)
print("Login Status:", r_login.status_code)
token = r_login.json().get("access_token")
print("Access Token received:", "YES" if token else "NO")

print("\n--- 3. Testing Secure Profile Creation (Patient: Sarah Connor) ---")
headers = {"Authorization": f"Bearer {token}"}
patient_data = {
    "full_name": "Sarah Connor",
    "age": 28,
    "gender": "Female"
}
r_prof = requests.post(f"{base_url}/profiles", json=patient_data, headers=headers)
print("Create Profile Status:", r_prof.status_code)
print("Create Profile Response:", r_prof.json())

print("\n--- 4. Testing Secure Profile Fetching ---")
r_get = requests.get(f"{base_url}/profiles", headers=headers)
print("Get Profiles Status:", r_get.status_code)
print("Get Profiles Response:", r_get.json())
