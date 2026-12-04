from pydantic import BaseModel
from typing import Optional

class UserProfileBase(BaseModel):
    full_name: str
    date_of_birth: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    weight_kg: Optional[str] = None
    height_cm: Optional[str] = None
    blood_type: Optional[str] = None
    ethnicity: Optional[str] = None

    contact_number: Optional[str] = None
    emergency_contact_name: Optional[str] = None
    emergency_contact_relationship: Optional[str] = None
    emergency_contact_number: Optional[str] = None

    drug_allergies: Optional[str] = "None"
    food_allergies: Optional[str] = "None"
    environmental_allergies: Optional[str] = "None"

    smoking_frequency: Optional[str] = "Never"
    alcohol_consumption: Optional[str] = "Never"
    exercise_habit: Optional[str] = "Active"
    sleep_quality: Optional[str] = "Good"
    stress_level: Optional[str] = "Low"

    chronic_conditions: Optional[str] = "None"
    past_surgeries: Optional[str] = "None"
    current_medications: Optional[str] = "None"
    family_history: Optional[str] = "None"

class UserProfileCreate(UserProfileBase):
    pass

class UserProfileUpdate(UserProfileBase):
    pass

class UserProfileResponse(UserProfileBase):
    id: int
    account_id: int

    class Config:
        from_attributes = True

# --- Account Schemas ---
class AccountCreate(BaseModel):
    email: str
    password: str

class AccountResponse(BaseModel):
    id: int
    email: str

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

class GoogleAuthRequest(BaseModel):
    id_token: Optional[str] = None
    token: Optional[str] = None

    @property
    def resolved_token(self) -> str:
        return self.id_token or self.token or ""

