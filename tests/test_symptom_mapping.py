import sys
import os

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, base_dir)

from models.symptom_mapper import SymptomMapper
from data.dataset_loader import DatasetLoader

# Load columns
print("Loading columns...")
dataset_path = os.path.join(base_dir, 'data', 'Final_Augmented_dataset_Diseases_and_Symptoms.csv')
if not os.path.exists(dataset_path):
    dataset_path = r'C:\Users\HP\Desktop\TRIAGECARE ASSETS\Final_Augmented_dataset_Diseases_and_Symptoms.csv'

loader = DatasetLoader(dataset_path)
X, y = loader.load_and_preprocess()

mapper = SymptomMapper(dataset_feature_columns=X.columns.tolist())

chief_complaint = "I've had severe pain in my lower right stomach for the past 2 days. It started around my belly button but moved to the lower right side yesterday. The pain is sharp, constant, and I'd rate it an 8 out of 10 on the pain scale. It gets worse if I cough or move quickly. I've also been feeling really nauseous, haven't had an appetite, and threw up once this morning."
quick_symptoms = []

for t in [0.65]:
    features = mapper.map_symptoms(chief_complaint, quick_symptoms, threshold=t)
    print(f"\n--- Threshold {t} ---")
    for i, val in enumerate(features):
        if val == 1:
            print(mapper.clean_features[i])
