import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.symptom_mapper import SymptomMapper
import numpy as np

def test_mapper():
    print("Initializing test...")
    # Mock dataset columns
    dataset_cols = ['disease', 'fever', 'cough', 'nausea', 'headache', 'chest pain', 'dizziness']
    
    # Exclude 'disease' since the mapper ignores the first column usually or we just pass the symptom columns
    symptom_cols = dataset_cols[1:]
    
    mapper = SymptomMapper(dataset_feature_columns=symptom_cols)
    
    chief_complaint = "I feel very hot, my head hurts and the room is spinning."
    quick_symptoms = []
    
    print(f"\nProcessing chief complaint: '{chief_complaint}'")
    feature_array = mapper.map_symptoms(chief_complaint, quick_symptoms, threshold=0.7)
    
    print("\nExtracted Symptoms:")
    for idx, col in enumerate(symptom_cols):
        if feature_array[idx] == 1:
            print(f"- {col}")

if __name__ == "__main__":
    test_mapper()
