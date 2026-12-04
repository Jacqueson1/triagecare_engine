import os
import sys

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, base_dir)

from database.database import SessionLocal, engine
from database import models
from database.auth import get_password_hash

def seed():
    models.Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    if db.query(models.UserProfileDB).count() == 0:
        # Ensure a demo account exists for the profile
        account = db.query(models.AccountDB).first()
        if not account:
            account = models.AccountDB(
                email="demo@clinic.com",
                hashed_password=get_password_hash("demo1234")
            )
            db.add(account)
            db.commit()
            db.refresh(account)

        profile = models.UserProfileDB(
            account_id=account.id,
            full_name="Jane Doe",
            date_of_birth="12/05/1995",
            age=31,
            gender="Female",
            weight_kg="65 kg",
            height_cm="168 cm",
            blood_type="O+",
            ethnicity="Caucasian",
            contact_number="+1 555-1234-567",
            emergency_contact_name="John Doe",
            emergency_contact_relationship="Spouse",
            emergency_contact_number="+1 555-9876-543",
            drug_allergies="Penicillin",
            food_allergies="Peanuts",
            environmental_allergies="None reported",
            smoking_frequency="Never",
            alcohol_consumption="Occasional",
            exercise_habit="Active",
            sleep_quality="Good",
            stress_level="Moderate",
            chronic_conditions="Asthma",
            past_surgeries="Appendectomy (2015)",
            current_medications="Albuterol inhaler",
            family_history="Heart disease (father)"
        )
        db.add(profile)
        db.commit()
        print("Database seeded with Jane Doe (linked to demo account)!")
    else:
        print("Database already seeded.")
    db.close()

if __name__ == "__main__":
    seed()
