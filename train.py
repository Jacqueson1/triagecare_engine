import os
from sklearn.model_selection import train_test_split
from data.dataset_loader import DatasetLoader
from models.xgboost_classifier import DiseaseClassifier

def main():
    print("=== TriageCare AI Engine Training Script ===")
    
    # 1. Load Dataset (merge clinically indistinguishable pairs + filter classes with < 10 samples)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, 'data', 'Final_Augmented_dataset_Diseases_and_Symptoms.csv')
    if not os.path.exists(dataset_path):
        dataset_path = r'C:\Users\HP\Desktop\TRIAGECARE ASSETS\Final_Augmented_dataset_Diseases_and_Symptoms.csv'
        
    loader = DatasetLoader(dataset_path)
    X, y = loader.load_and_preprocess(min_samples=10, merge_similar=True)

    # 2. Resample to balance minority (floor=30) and majority (cap=400) classes
    X_res, y_res = loader.resample_data(X, y, min_count=30, max_count=400, seed=42)

    # 3. 90/10 split for early stopping
    X_train, X_val, y_train, y_val = train_test_split(
        X_res, y_res, test_size=0.1, random_state=42, stratify=y_res
    )
    
    # 4. Train Classifier (tuned hyperparameters + CUDA + early stopping)
    classifier = DiseaseClassifier()
    classifier.train(
        X_train, y_train,
        sample_weights=None,
        eval_set=(X_val, y_val),
        early_stopping_rounds=15,
        use_cuda=True,
        verbose=10
    )
    
    # 5. Save Model
    os.makedirs('saved_models', exist_ok=True)
    model_path = 'saved_models/xgboost_model.json'
    le_path = 'saved_models/label_encoder.pkl'
    
    print(f"Saving model to {model_path}...")
    classifier.save_model(model_path, le_path)
    
    print("Training completely finished! You can now run the API.")

if __name__ == "__main__":
    main()
