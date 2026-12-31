"""
Option 1 Evaluation Script (Branch: feature/merge-disease)
Benchmarks:
  - Conservative clinical disease merging (merge_similar=True)
  - min_samples=10 (Option B)
  - Training-only resampling: min_count=30, max_count=400
  - Same 80/20 stratified split (random_state=42) + 90/10 internal early-stopping split
  - Same tuned XGBoost config: lr=0.1, n_estimators=250, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=15

Does NOT overwrite saved_models/. Run train.py separately once you approve the metrics.
"""
import os
import json
import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
)
from data.dataset_loader import DatasetLoader
from models.xgboost_classifier import DiseaseClassifier


def main():
    print("=== TriageCare Option 1 Evaluation (merge_similar=True, min_samples=10) ===")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "data", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    if not os.path.exists(dataset_path):
        dataset_path = r"C:\Users\HP\Desktop\TRIAGECARE ASSETS\Final_Augmented_dataset_Diseases_and_Symptoms.csv"

    loader = DatasetLoader(dataset_path)
    X, y = loader.load_and_preprocess(min_samples=10, merge_similar=True)

    # 80/20 stratified held-out split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split -> Train: {len(X_train)}, Test: {len(X_test)}, Classes: {y.nunique()}")

    # Resample ONLY training data (test set untouched)
    X_train_res, y_train_res = loader.resample_data(
        X_train, y_train, min_count=30, max_count=400, seed=42
    )

    # Carve out 10% internal validation split for leak-free early stopping
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_res, y_train_res, test_size=0.1, random_state=42, stratify=y_train_res
    )
    print(f"Inner split -> Train: {len(X_tr)}, Val: {len(X_val)}")

    classifier = DiseaseClassifier()
    t0 = time.time()
    classifier.train(
        X_tr,
        y_tr,
        sample_weights=None,
        eval_set=(X_val, y_val),
        early_stopping_rounds=15,
        use_cuda=True,
        verbose=10,
    )
    train_time = time.time() - t0
    best_iter = getattr(classifier.model, "best_iteration", None)
    print(f"Training completed in {train_time:.2f}s (best_iteration={best_iter})")

    y_test_enc = classifier.label_encoder.transform(y_test)
    t1 = time.time()
    y_proba = classifier.model.predict_proba(X_test)
    inf_time = time.time() - t1
    y_pred = np.argmax(y_proba, axis=1)

    accuracy = accuracy_score(y_test_enc, y_pred)
    macro_precision = precision_score(y_test_enc, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_test_enc, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_test_enc, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_test_enc, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_test_enc, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_test_enc, y_pred, average="weighted", zero_division=0)

    n_classes = y_proba.shape[1]
    top3 = top_k_accuracy_score(y_test_enc, y_proba, k=3, labels=range(n_classes))
    top5 = top_k_accuracy_score(y_test_enc, y_proba, k=5, labels=range(n_classes))

    print("\n" + "=" * 60)
    print("OPTION 1 RESULTS (merge_similar=True, min_samples=10)")
    print("=" * 60)
    print(f"Classes:            {n_classes}")
    print(f"Top-1 Accuracy:     {accuracy*100:.2f}%")
    print(f"Top-3 Accuracy:     {top3*100:.2f}%")
    print(f"Top-5 Accuracy:     {top5*100:.2f}%")
    print(f"Macro Precision:    {macro_precision*100:.2f}%")
    print(f"Macro Recall:       {macro_recall*100:.2f}%")
    print(f"Macro F1-Score:     {macro_f1*100:.2f}%")
    print(f"Weighted Precision: {weighted_precision*100:.2f}%")
    print(f"Weighted Recall:    {weighted_recall*100:.2f}%")
    print(f"Weighted F1-Score:  {weighted_f1*100:.2f}%")
    print(f"Latency:            {inf_time/len(X_test)*1000:.4f} ms/sample")

    results = {
        "merge_similar": True,
        "min_samples": 10,
        "train_oversample_floor": 30,
        "train_undersample_cap": 400,
        "total_classes": int(n_classes),
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "train_time_seconds": float(train_time),
        "inference_ms_per_sample": float(inf_time / len(X_test) * 1000),
        "top_1_accuracy": float(accuracy),
        "top_3_accuracy": float(top3),
        "top_5_accuracy": float(top5),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
    }

    out_path = os.path.join(base_dir, "eval_option1_merged.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()
