from models.xgboost_classifier import DiseaseClassifier
from models.symptom_mapper import SymptomMapper
from models.rules_engine import MTSEngine

class TriageOrchestrator:
    """
    Orchestrates the pipeline:
    1. UI Symptoms -> SymptomMapper -> feature_array
    2. feature_array -> DiseaseClassifier -> (disease, confidence)
    3. UI Vitals + Medical History + predicted_disease -> MTSEngine -> MTS result
    4. Combines all into the final Data Contract for the UI.
    """
    def __init__(self, classifier: DiseaseClassifier, mapper: SymptomMapper, rules_engine: MTSEngine):
        self.classifier = classifier
        self.mapper = mapper
        self.rules_engine = rules_engine

    def process_triage(self, symptom_data: dict, vitals_data: dict, medical_history: dict) -> dict:
        """
        Executes the full pipeline and returns the UI payload.
        """
        chief_complaint = symptom_data.get('chief_complaint', '')
        quick_symptoms = symptom_data.get('quick_symptoms', [])
        
        feature_array = self.mapper.map_symptoms(chief_complaint, quick_symptoms)
        all_predictions = self.classifier.predict_all(feature_array)
        
        gender = str(medical_history.get('gender', '')).lower()
        
        # Gender filters
        female_only = {'hyperemesis gravidarum', 'endometriosis', 'ovarian cyst', 'cervical cancer', 'polycystic ovary syndrome', 'pregnancy', 'ectopic pregnancy', 'vulvar disorder', 'vaginitis'}
        male_only = {'prostate cancer', 'benign prostatic hyperplasia', 'testicular torsion', 'prostatitis', 'penile cancer'}
        
        top_diseases = []
        for p in all_predictions:
            d_lower = p['disease'].lower()
            if gender == 'male' and d_lower in female_only:
                continue
            if gender == 'female' and d_lower in male_only:
                continue
                
            top_diseases.append(p)
            if len(top_diseases) == 3:
                break
        
        # Use the #1 permitted disease for the rules engine reason
        top_predicted_disease = top_diseases[0]['disease'] if top_diseases else "Unknown"
        
        mts_result = self.rules_engine.evaluate(vitals_data, medical_history, top_predicted_disease, chief_complaint)
        
        return {
            "top_diseases": top_diseases,
            "mts_level": mts_result['mts_level'],
            "mts_zone_name": mts_result['mts_zone_name'],
            "recommended_healthcare": mts_result['recommended_healthcare'],
            "recommendation_reason": mts_result['recommendation_reason']
        }
