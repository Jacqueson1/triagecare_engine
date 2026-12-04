import xgboost as xgb
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

class DiseaseClassifier:
    """
    XGBoost Classifier for predicting diseases based on binary symptom features.
    """
    def __init__(self):
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            n_estimators=250,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method='hist', # Faster training for large datasets
            random_state=42
        )
        self.label_encoder = LabelEncoder()
        self.classes_ = None

    def train(self, X_train, y_train, sample_weights=None, eval_set=None, early_stopping_rounds=None, use_cuda: bool = False, verbose=10):
        """
        Trains the XGBoost model with optional sample weighting, validation early stopping,
        and CUDA acceleration.
        """
        print("Encoding labels...")
        y_encoded = self.label_encoder.fit_transform(y_train)
        self.classes_ = self.label_encoder.classes_

        if use_cuda:
            self.model.set_params(device='cuda')
        if early_stopping_rounds is not None:
            self.model.set_params(early_stopping_rounds=early_stopping_rounds)

        fit_kwargs = {"sample_weight": sample_weights, "verbose": verbose}
        if eval_set is not None:
            X_val, y_val = eval_set
            y_val_encoded = self.label_encoder.transform(y_val)
            fit_kwargs["eval_set"] = [(X_val, y_val_encoded)]
        
        print("Training XGBoost model. This may take some time...")
        self.model.fit(X_train, y_encoded, **fit_kwargs)
        print("Training complete.")

    def predict_all(self, feature_array: np.ndarray) -> list:
        """
        Returns a list of all diseases and their probabilities sorted highest to lowest.
        [{'disease': str, 'confidence': float}, ...]
        """
        if feature_array.ndim == 1:
            feature_array = feature_array.reshape(1, -1)
            
        probs = self.model.predict_proba(feature_array)[0]
        
        sorted_indices = np.argsort(probs)[::-1]
        diseases = self.label_encoder.inverse_transform(sorted_indices)
        
        results = []
        for i, idx in enumerate(sorted_indices):
            results.append({
                "disease": diseases[i],
                "confidence": float(probs[idx])
            })
            
        return results

    def evaluate(self, X_test, y_test):
        """
        Evaluates model accuracy and prints classification reports.
        """
        y_encoded = self.label_encoder.transform(y_test)
        y_pred = self.model.predict(X_test)
        print(classification_report(y_encoded, y_pred, target_names=self.classes_))
        
    def save_model(self, model_path: str, le_path: str):
        self.model.save_model(model_path)
        joblib.dump(self.label_encoder, le_path)
        
    def load_model(self, model_path: str, le_path: str):
        self.model.load_model(model_path)
        self.label_encoder = joblib.load(le_path)
        self.classes_ = self.label_encoder.classes_
