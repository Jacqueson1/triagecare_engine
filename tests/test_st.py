from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def test_st():
    print("Loading all-MiniLM-L6-v2...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    chief_complaint = "I feel very hot, my head hurts and the room is spinning."
    symptoms = ["fever", "cough", "headache", "nausea", "chest pain", "shortness of breath", "fatigue", "dizziness", "abdominal pain", "vomiting", "sore throat"]
    
    # Encode chief complaint
    cc_emb = model.encode([chief_complaint])
    
    # Encode symptoms
    symp_embs = model.encode(symptoms)
    
    # Calculate similarities
    similarities = cosine_similarity(cc_emb, symp_embs)[0]
    
    print("\nSimilarities for chief complaint:", chief_complaint)
    for symp, sim in zip(symptoms, similarities):
        print(f"{symp}: {sim:.4f}")

if __name__ == "__main__":
    test_st()
