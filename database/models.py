from typing import List, Optional
from datetime import datetime
from sqlalchemy import Integer, String, Boolean, ForeignKey, DateTime, Text
from sqlalchemy.orm import relationship, Mapped, mapped_column
from .database import Base

class AccountDB(Base):
    __tablename__ = "accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String)
    
    profiles: Mapped[List["UserProfileDB"]] = relationship("UserProfileDB", back_populates="account")
    triage_histories: Mapped[List["TriageHistoryDB"]] = relationship("TriageHistoryDB", back_populates="account")

class UserProfileDB(Base):
    __tablename__ = "user_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    account_id: Mapped[int] = mapped_column(Integer, ForeignKey("accounts.id"))
    
    account: Mapped[AccountDB] = relationship("AccountDB", back_populates="profiles")
    
    # 1. Personal & Body Metric
    full_name: Mapped[Optional[str]] = mapped_column(String, index=True, default=None)
    date_of_birth: Mapped[Optional[str]] = mapped_column(String, default=None)
    age: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    gender: Mapped[Optional[str]] = mapped_column(String, default=None)
    weight_kg: Mapped[Optional[str]] = mapped_column(String, default=None)
    height_cm: Mapped[Optional[str]] = mapped_column(String, default=None)
    blood_type: Mapped[Optional[str]] = mapped_column(String, default=None)
    ethnicity: Mapped[Optional[str]] = mapped_column(String, default=None)

    # 2. Contact Information
    contact_number: Mapped[Optional[str]] = mapped_column(String, default=None)
    emergency_contact_name: Mapped[Optional[str]] = mapped_column(String, default=None)
    emergency_contact_relationship: Mapped[Optional[str]] = mapped_column(String, default=None)
    emergency_contact_number: Mapped[Optional[str]] = mapped_column(String, default=None)

    # 3. Allergies & Intolerances (Storing as comma-separated strings for SQLite simplicity)
    drug_allergies: Mapped[Optional[str]] = mapped_column(String, default="None")
    food_allergies: Mapped[Optional[str]] = mapped_column(String, default="None")
    environmental_allergies: Mapped[Optional[str]] = mapped_column(String, default="None")

    # 4. Lifestyle & Habits
    smoking_frequency: Mapped[Optional[str]] = mapped_column(String, default="Never")
    alcohol_consumption: Mapped[Optional[str]] = mapped_column(String, default="Never")
    exercise_habit: Mapped[Optional[str]] = mapped_column(String, default="Active")
    sleep_quality: Mapped[Optional[str]] = mapped_column(String, default="Good")
    stress_level: Mapped[Optional[str]] = mapped_column(String, default="Low")

    # 5. Medical History
    chronic_conditions: Mapped[Optional[str]] = mapped_column(String, default="None")
    past_surgeries: Mapped[Optional[str]] = mapped_column(String, default="None")
    current_medications: Mapped[Optional[str]] = mapped_column(String, default="None")
    family_history: Mapped[Optional[str]] = mapped_column(String, default="None")

class TriageHistoryDB(Base):
    __tablename__ = "triage_histories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    account_id: Mapped[int] = mapped_column(Integer, ForeignKey("accounts.id"), index=True)
    user_profile_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("user_profiles.id"), nullable=True)

    patient_name: Mapped[str] = mapped_column(String, default="Patient")
    chief_complaint: Mapped[str] = mapped_column(String)
    mts_level: Mapped[int] = mapped_column(Integer, default=3)
    mts_zone_name: Mapped[str] = mapped_column(String, default="Yellow Zone")
    top_disease: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    created_date: Mapped[str] = mapped_column(String)
    created_time: Mapped[str] = mapped_column(String)

    report_data_json: Mapped[str] = mapped_column(Text)
    patient_profile_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    account: Mapped["AccountDB"] = relationship("AccountDB", back_populates="triage_histories")
    profile: Mapped[Optional["UserProfileDB"]] = relationship("UserProfileDB")
