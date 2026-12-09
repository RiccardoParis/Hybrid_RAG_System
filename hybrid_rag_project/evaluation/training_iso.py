import os
import json
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Mappatura delle 5 classi
LABEL_MAP = {
    "sql": 0,
    "graph": 1,
    "vector": 2,
    "multi": 3,
    "no_retrieval": 4
}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

def load_and_prepare_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    texts = [item['query'] for item in data]
    labels = [LABEL_MAP[item['expected_route']] for item in data]
    
    return Dataset.from_dict({"text": texts, "label": labels})

def train():
    print("🚀 Inizio addestramento del Router Isomorfo (DistilRoBERTa-base)...")
    
    # 1. Carichiamo SOLO il Train Set (250 campioni). Il Test Set resta intoccato.
    train_dataset = load_and_prepare_data('data/iso_train_set.json')
    print(f" -> Caricati {len(train_dataset)} campioni di training.")
    
    # 2. Inizializzazione Tokenizer e Modello Base
    model_name = "distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
        
    print("⏳ Tokenizzazione in corso...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=5,
        id2label=ID_TO_LABEL,
        label2id=LABEL_MAP
    )
    
    # 3. Configurazione Iperparametri
    # Nel tuo training_iso.py
    training_args = TrainingArguments(
        output_dir="./models/iso_router_checkpoints",
        eval_strategy="no",               
        save_strategy="no",               
        learning_rate=2e-5,               
        per_device_train_batch_size=8,    
        num_train_epochs=10,  # Aumentato a 10 per gestire il linguaggio cinematografico
        weight_decay=0.01,
        report_to="none"                  
    )
    
    # 4. Inizializzazione Trainer
    # Rimosso l'argomento tokenizer (non più supportato nelle nuove versioni)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train
    )
    
    # 5. Avvio Addestramento
    print("\n🔥 Avvio del loop di training (3 epoche fisse)...")
    trainer.train()
    
    # 6. Salvataggio del modello finale e del tokenizer
    final_model_path = "./models/iso_router_model"
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path) # Il tokenizer viene salvato manualmente qui
    
    print(f"\n✅ Addestramento completato in modo pulito!")
    print(f" -> Il router è salvato in: '{final_model_path}'")
    print(f" -> Il test set ('iso_test_set.json') è rimasto intatto e pronto per la valutazione finale.")

if __name__ == "__main__":
    train()