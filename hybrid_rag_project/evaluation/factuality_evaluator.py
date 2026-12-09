import pandas as pd
import json
import re

# 1. Carica il Gold Standard
with open("data/gold_standard_template.json", "r") as f:
    gold_data = json.load(f)
gold_dict = {item['Query_ID']: str(item.get('gold_answer', '')).lower() for item in gold_data}

def extract_numbers(text):
    if not isinstance(text, str): return set()
    clean_text = text.replace(',', '')
    return set(re.findall(r'\b\d+(?:\.\d+)?\b', clean_text))

def evaluate_factuality(csv_path):
    df = pd.read_csv(csv_path)
    correct_count = 0
    total_eval = 0
    
    for idx, row in df.iterrows():
        qid = row['Query_ID']
        if row['Expected_Route'] not in ['sql', 'graph']:
            continue # Valutiamo la correttezza esatta solo su dati strutturati
            
        total_eval += 1
        ai_answer = str(row['Final_Answer']).lower()
        gold_answer = gold_dict.get(qid, "")
        
        # Logica di Match per SQL (Numeri esatti)
        if row['Expected_Route'] == 'sql':
            gold_nums = extract_numbers(gold_answer)
            ai_nums = extract_numbers(ai_answer)
            if gold_nums and gold_nums.intersection(ai_nums):
                correct_count += 1
                
        # Logica di Match per Graph (Entità esatte)
        elif row['Expected_Route'] == 'graph':
            # Se la risposta gold (es. "Zac Efron") è contenuta nella risposta AI
            gold_entities = [e.strip() for e in gold_answer.split(',')]
            matched = all(entity in ai_answer for entity in gold_entities if entity)
            if matched and gold_entities:
                correct_count += 1

    accuracy = (correct_count / total_eval) * 100 if total_eval > 0 else 0
    print(f"File: {csv_path} | Factuality Accuracy: {accuracy:.2f}% ({correct_count}/{total_eval})")

print("--- FACTUALITY BENCHMARK ---")
evaluate_factuality("eval_results_isobase.csv")
evaluate_factuality("eval_results_isovector.csv")
evaluate_factuality("eval_results_isomulti.csv")