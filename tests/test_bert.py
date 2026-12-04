import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

def test_clinical_bert():
    tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
    model = AutoModel.from_pretrained("medicalai/ClinicalBERT")

    # Example chief complaint
    chief_complaint = "I have a very bad headache and I've been feeling nauseous since yesterday."
    
    # Possible symptoms
    symptoms = ["fever", "cough", "headache", "nausea", "chest pain", "shortness of breath", "fatigue", "dizziness", "abdominal pain", "vomiting", "sore throat"]
    
    # Encode chief complaint
    encoded_cc = tokenizer(chief_complaint, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        cc_output = model(**encoded_cc)
        cc_embedding = cc_output.last_hidden_state[:, 0, :].numpy()
        
    # Encode symptoms
    encoded_symptoms = tokenizer(symptoms, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        symp_output = model(**encoded_symptoms)
        symp_embeddings = symp_output.last_hidden_state[:, 0, :].numpy()
        
    # Calculate similarities
    similarities = cosine_similarity(cc_embedding, symp_embeddings)[0]
    
    print("Similarities:")
    for symp, sim in zip(symptoms, similarities):
        print(f"{symp}: {sim:.4f}")

if __name__ == "__main__":
    test_clinical_bert()
