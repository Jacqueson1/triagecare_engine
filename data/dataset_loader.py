import pandas as pd
import numpy as np

# Conservative clinical merge map for pairs that cannot be reliably separated
# from binary symptom checkboxes alone (require lab, imaging, or visual exam)
# plus ultra-rare anatomical open wound subtypes (< 10 samples each).
DISEASE_MERGE_MAP = {
    # GI: indistinguishable without stool/lab workup
    "infectious gastroenteritis": "gastroenteritis",
    "noninfectious gastroenteritis": "gastroenteritis",
    # Biliary: indistinguishable without ultrasound
    "cholecystitis": "gallbladder disorder",
    "gallstone": "gallbladder disorder",
    # Urinary: indistinguishable without urinalysis
    "cystitis": "urinary / bladder disorder",
    "temporary or benign blood in urine": "urinary / bladder disorder",
    "bladder disorder": "urinary / bladder disorder",
    # Dental: all route to dental care
    "dental caries": "dental / tooth disorder",
    "tooth abscess": "dental / tooth disorder",
    "tooth disorder": "dental / tooth disorder",
    "gum disease": "dental / tooth disorder",
    # Dermatology: requires visual/dermatoscopy exam
    "skin polyp": "benign skin lesion / skin disorder",
    "seborrheic keratosis": "benign skin lesion / skin disorder",
    "skin disorder": "benign skin lesion / skin disorder",
    # Ophthalmology: requires slit-lamp exam
    "dry eye of unknown cause": "ocular surface / corneal disorder",
    "corneal disorder": "ocular surface / corneal disorder",
    # Psychiatry: requires longitudinal history
    "psychotic disorder": "psychotic spectrum disorder",
    "schizophrenia": "psychotic spectrum disorder",
    # Ultra-rare open wound anatomical subtypes (< 10 samples each)
    "open wound of the back": "open wound",
    "open wound of the finger": "open wound",
    "open wound of the shoulder": "open wound",
    "open wound of the hand": "open wound",
    "open wound of the face": "open wound",
    "open wound of the abdomen": "open wound",
    "open wound of the jaw": "open wound",
    "open wound of the cheek": "open wound",
    "open wound due to trauma": "open wound",
    "open wound of the chest": "open wound",
    "open wound of the knee": "open wound",
    "open wound of the head": "open wound",
}

class DatasetLoader:
    """
    Handles loading the large CSV dataset, extracting column names,
    and computing class weights for XGBoost training.
    """
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.feature_columns = []
        self.disease_classes = []

    def load_and_preprocess(self, min_samples: int = 0, merge_similar: bool = False):
        """
        Loads the dataset, optionally merges clinically indistinguishable disease
        labels (`merge_similar=True`) and filters out classes with fewer than
        `min_samples` records, separates X (features) and y (target), and extracts
        the exact symptom column names for the SymptomMapper.
        Returns (X, y)
        """
        print(f"Loading dataset from {self.csv_path}...")
        df = pd.read_csv(self.csv_path)

        if merge_similar:
            before_classes = df['diseases'].nunique()
            df['diseases'] = df['diseases'].replace(DISEASE_MERGE_MAP)
            after_classes = df['diseases'].nunique()
            print(f"Merged similar diseases: {before_classes} -> {after_classes} classes ({before_classes - after_classes} consolidated)")

        if min_samples and min_samples > 1:
            counts = df['diseases'].value_counts()
            valid_classes = counts[counts >= min_samples].index
            removed = len(counts) - len(valid_classes)
            df = df[df['diseases'].isin(valid_classes)].reset_index(drop=True)
            print(f"Filtered out {removed} classes with < {min_samples} samples. Remaining samples: {len(df)}")
        
        # 'diseases' is the target column
        y = df['diseases']
        X = df.drop(columns=['diseases'])
        
        self.feature_columns = X.columns.tolist()
        self.disease_classes = sorted(y.unique().tolist())
        
        print(f"Dataset loaded. Features: {len(self.feature_columns)}, Classes: {len(self.disease_classes)}")
        return X, y

    def get_sample_weights(self, y, alpha: float = 0.5, max_weight: float = 10.0) -> np.ndarray:
        """
        Computes dampened and capped class weights to handle extreme dataset imbalance
        without destabilizing XGBoost gradients:
            w_c = min((N_max / n_c) ** alpha, max_weight)
        Weights are normalized to mean 1.0 to preserve the effective learning rate.
        """
        print(f"Computing dampened sample weights (alpha={alpha}, max_weight={max_weight})...")
        counts = pd.Series(y).value_counts()
        n_max = counts.max()
        class_weights = ((n_max / counts) ** alpha).clip(upper=max_weight)
        weights = pd.Series(y).map(class_weights).to_numpy(dtype=np.float32)
        weights = weights / weights.mean()
        return weights

    def resample_data(self, X: pd.DataFrame, y: pd.Series, min_count: int = 30, max_count: int = 400, seed: int = 42):
        """
        Balances class distribution by oversampling minority classes up to `min_count`
        and capping majority classes at `max_count` (training data only).
        """
        print(f"Resampling data (min_count={min_count}, max_count={max_count})...")
        rng = np.random.RandomState(seed)
        df_combined = X.copy()
        df_combined['__target__'] = y.values

        parts = []
        for _, group in df_combined.groupby('__target__'):
            n = len(group)
            if n < min_count:
                parts.append(group.sample(n=min_count, replace=True, random_state=rng.randint(0, 10**6)))
            elif n > max_count:
                parts.append(group.sample(n=max_count, replace=False, random_state=rng.randint(0, 10**6)))
            else:
                parts.append(group)

        resampled = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        y_res = resampled['__target__']
        X_res = resampled.drop(columns=['__target__'])
        print(f"Resampled dataset size: {len(X_res)} samples across {y_res.nunique()} classes.")
        return X_res, y_res
