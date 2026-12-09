import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def measure_router_latency(model_path="distilroberta-base-router", iterations=100):
    print("Caricamento modello DistilRoBERTa...")
    device = torch.device("cpu") # Forziamo la CPU per dimostrare l'efficienza
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    except Exception as e:
        print(f"Modello non trovato in {model_path}. Usa 'distilroberta-base' per un test approssimativo.")
        tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
        model = AutoModelForSequenceClassification.from_pretrained("distilroberta-base").to(device)

    # Mock del contesto del router (Query + Metadati compatti)
    state_text = "[USER QUERY]\nWhat are the side effects of Vemurafenib?\n\n[AVAILABLE SCHEMAS]\nVector: text\nGraph: nodes\nSQL: tables"
    inputs = tokenizer(state_text, return_tensors="pt", truncation=True, padding=True).to(device)

    print("Esecuzione Warm-up (10 iterazioni)...")
    for _ in range(10):
        with torch.no_grad():
            model(**inputs)

    print(f"Misurazione in corso ({iterations} iterazioni)...")
    start_time = time.perf_counter()
    for _ in range(iterations):
        with torch.no_grad():
            model(**inputs)
    end_time = time.perf_counter()

    avg_latency_ms = ((end_time - start_time) / iterations) * 1000
    print(f"Latenza media di inferenza su CPU: {avg_latency_ms:.2f} ms")

if __name__ == "__main__":
    measure_router_latency()