import sys
import os
import pandas as pd
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, base_dir)

from data.dataset_loader import DatasetLoader

dataset_path = os.path.join(base_dir, 'data', 'Final_Augmented_dataset_Diseases_and_Symptoms.csv')
if not os.path.exists(dataset_path):
    dataset_path = r'C:\Users\HP\Desktop\TRIAGECARE ASSETS\Final_Augmented_dataset_Diseases_and_Symptoms.csv'

loader = DatasetLoader(dataset_path)
X, y = loader.load_and_preprocess()

df = pd.read_csv(dataset_path)

# Let's find rows where disease == 'abdominal hernia'
appendicitis_rows = df[df['diseases'].str.lower() == 'abdominal hernia']

print(f"Number of hernia rows: {len(appendicitis_rows)}")

if len(appendicitis_rows) > 0:
    # Print the features that are '1' for the first few appendicitis rows
    print("\nFeatures for hernia:")
    for idx, row in appendicitis_rows.head(3).iterrows():
        features = [col for col in X.columns if row[col] == 1]
        print(f"Row {idx}: {features}")
