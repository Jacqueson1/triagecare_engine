import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SymptomMapper:
    """
    Maps free-text chief complaints and predefined 'quick symptoms' from the UI
    to the exact 1/0 binary feature array expected by the dataset.
    Uses Sentence-Transformers for semantic matching of the chief complaint.
    """
    def __init__(self, dataset_feature_columns: list):
        # The exact order of symptoms from the dataset (excluding the 'diseases' column)
        self.feature_columns = [str(col).lower().strip() for col in dataset_feature_columns]
        self.clean_features = [col.replace('_', ' ') for col in self.feature_columns]
        
        # Direct mapping from UI Quick Symptoms to dataset columns
        # Note: maps to ALL relevant dataset columns for each quick symptom
        self.quick_symptom_map = {
            'Fever': ['fever'],
            'Cough': ['cough'],
            'Nausea': ['nausea'],
            'Headache': ['headache', 'frontal headache'],
            'Chest Pain': ['sharp chest pain', 'burning chest pain', 'chest tightness'],
            'Shortness of Breath': ['shortness of breath', 'difficulty breathing'],
            'Fatigue': ['fatigue', 'weakness'],
            'Dizziness': ['dizziness', 'fainting'],
            'Abdominal Pain': ['sharp abdominal pain', 'lower abdominal pain', 'upper abdominal pain']
        }

        # Initialize SentenceTransformer for semantic matching
        print("Initializing SentenceTransformer for symptom translation...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Pre-compute embeddings for all dataset symptoms to speed up API inference
        print("Pre-computing dataset symptom embeddings...")
        self.symptom_embeddings = self.model.encode(self.clean_features)
        print("Sentence Transformer and symptom embeddings are ready!")

    def map_symptoms(self, chief_complaint: str, quick_symptoms: list, threshold: float = 0.65) -> np.ndarray:
        """
        Converts UI inputs into a 1D numpy array of 1s and 0s matching the dataset feature columns.
        """
        feature_array = np.zeros(len(self.feature_columns), dtype=int)
        
        complaint_lower = chief_complaint.lower()
        
        # Replace common synonyms to help both the embedding and the exact keyword matcher
        synonyms = {
            "nauseous": "nausea",
            "threw up": "vomiting",
            "throw up": "vomiting",
            "vomit": "vomiting",
            "lower right stomach": "lower abdominal pain",
            "stomach ache": "sharp abdominal pain",
            "tummy ache": "sharp abdominal pain",
            "feverish": "fever",
            "belly button": "stomach bloating", # prevents matching 'irregular belly button' (hernia)
            # Cardiac & Respiratory Synonyms
            "heavy pressure": "chest tightness sharp chest pain",
            "pressure on chest": "chest tightness sharp chest pain",
            "chest pressure": "chest tightness sharp chest pain",
            "tightness in chest": "chest tightness",
            "tight chest": "chest tightness",
            "hard to breathe": "difficulty breathing shortness of breath",
            "trouble breathing": "difficulty breathing shortness of breath",
            "cannot breathe": "difficulty breathing shortness of breath",
            "short of breath": "shortness of breath",
            "numbness": "arm pain paresthesia",
            "numb": "arm pain paresthesia",
            "cold sweat": "sweating",
            "sweating heavily": "sweating",
            "profuse sweating": "sweating",
            "heart racing": "increased heart rate palpitations",
            "fast heart": "increased heart rate",
            "rapid heart": "increased heart rate",
            "heart pounding": "palpitations increased heart rate"
        }
        for syn, target in synonyms.items():
            complaint_lower = complaint_lower.replace(syn, target)
        
        # 1. Map Quick Symptoms (Exact Match) — values can be str or list[str]
        for symptom in quick_symptoms:
            if symptom in self.quick_symptom_map:
                targets = self.quick_symptom_map[symptom]
                if isinstance(targets, str):
                    targets = [targets]
                for target_col in targets:
                    if target_col in self.feature_columns:
                        idx = self.feature_columns.index(target_col)
                        feature_array[idx] = 1
                    
        # 2. Map Chief Complaint via Semantic Similarity (chunked)
        if chief_complaint and chief_complaint.strip():
            # Split by common punctuation and conjunctions to evaluate shorter phrases
            chunks = re.split(r'[.,!?;\n]|\band\b', complaint_lower)
            chunks = [c.strip() for c in chunks if len(c.strip()) > 3]
            
            if chunks:
                chunk_embeddings = self.model.encode(chunks)
                similarities = cosine_similarity(chunk_embeddings, self.symptom_embeddings)
                
                # Check if any chunk matches a symptom above the threshold
                max_similarities = similarities.max(axis=0)
                for idx, sim_score in enumerate(max_similarities):
                    if sim_score >= threshold:
                        feature_array[idx] = 1
                    
        # 3. Fallback: Map Chief Complaint via Keyword Match
        for idx, col in enumerate(self.clean_features):
            if re.search(r'\b' + re.escape(col) + r'\b', complaint_lower):
                feature_array[idx] = 1
                
        return feature_array
