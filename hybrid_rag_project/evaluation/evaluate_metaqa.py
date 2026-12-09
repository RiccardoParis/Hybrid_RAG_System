import os
import sys
import time
import json
import pandas as pd
from dotenv import load_dotenv

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.graph_retriever import GraphRetriever
from src.router import GroqTokenCallback

load_dotenv()

def run_isolated_graph_evaluation(hop_level="1-hop", sample_size=500):
    print(f"\n{'='*50}\n🎬 AVVIO BENCHMARK METAQA (ISOLATO SU GRAFO): {hop_level.upper()}\n{'='*50}")
    
    test_file_path = f"data/MetaQA/vanilla/{hop_level}/qa_test.txt"
    
    if not os.path.exists(test_file_path):
        print(f"❌ File non trovato: {test_file_path}")
        sys.exit(1)
        
    print("Lettura del dataset in corso...")
    test_cases = []
    
    # Lettura più robusta del file di testo
    with open(test_file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            # Alcuni file potrebbero usare spazi multipli o un formato diverso,
            # ma lo standard MetaQA usa la tabulazione.
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                question = parts[0].strip()
                valid_answers = [ans.strip().lower() for ans in parts[1].split('|')]
                test_cases.append({"query": question, "answers": valid_answers})

    print(f"✅ Trovate {len(test_cases)} domande valide nel file di test.")
    
    if not test_cases:
        print("❌ ERRORE CRITICO: Il file è stato letto ma non contiene domande valide.")
        print("Verifica che il file contenga testo e che le domande e le risposte siano separate da una tabulazione.")
        sys.exit(1)
    
    test_cases = test_cases[:sample_size]
    total_queries = len(test_cases)
    print(f"🎯 Campionamento impostato su {total_queries} domande.")
    
    print("\nInizializzazione connessione Neo4j e caricamento schema...")
    retriever = GraphRetriever()
    
    checkpoint_file = f"metaqa_eval_isolated_{hop_level}.json"
    csv_filename = f"metaqa_results_isolated_{hop_level}.csv"
    
    results = []
    
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            print(f"[Checkpoint] Trovati {len(results)} risultati precedenti.")
        except json.JSONDecodeError:
            print("[Checkpoint] File corrotto ignorato. Ripartenza da zero.")
            results = []
        
    start_idx = len(results)
    
    if start_idx >= total_queries:
        print("\n✅ Tutti i test richiesti sono già presenti nel checkpoint.")
    
    for idx in range(start_idx, total_queries):
        item = test_cases[idx]
        query = item["query"]
        expected_answers = item["answers"]
        
        print(f"\n[{idx+1}/{total_queries}] Query: {query}")
        
        start_time = time.time()
        cb = GroqTokenCallback(model_name="openai/gpt-oss-20b")
        
        try:
            raw_response = retriever.ask(query, callbacks=[cb])
            
            # Estrazione sicura
            db_result_str = str(raw_response.get("result", "")).lower() if isinstance(raw_response, dict) else str(raw_response).lower()
            
            is_correct = 0
            for ans in expected_answers:
                if ans in db_result_str:
                    is_correct = 1
                    break
            
            latency = time.time() - start_time
            cost = cb.total_cost
            status_icon = "✅" if is_correct else "❌"
            
            print(f" -> Atteso: {expected_answers} {status_icon} | Latenza: {latency:.2f}s | Costo: ${cost:.5f}")
            print(f" -> DB Output: {db_result_str[:100]}...")

            results.append({
                "Hop_Level": hop_level,
                "Query_ID": idx + 1,
                "Query": query,
                "Expected_Answers": " | ".join(expected_answers),
                "DB_Raw_Result": db_result_str,
                "Is_Correct": is_correct,
                "Total_Cost_USD": cost,
                "Latency_sec": latency,
                "Input_Tokens": cb.input_tokens,
                "Output_Tokens": cb.output_tokens
            })
            
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=4)
                
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "rate limit" in error_msg.lower():
                print(f"\n🛑 [RATE LIMIT] Salvo ed esco. {checkpoint_file}")
                sys.exit(0)
            else:
                print(f" -> ⚠️ ERRORE: {e}")
                results.append({
                    "Hop_Level": hop_level,
                    "Query_ID": idx + 1,
                    "Query": query,
                    "Expected_Answers": " | ".join(expected_answers),
                    "DB_Raw_Result": f"Errore: {str(e)}",
                    "Is_Correct": 0,
                    "Total_Cost_USD": cb.total_cost,
                    "Latency_sec": time.time() - start_time,
                    "Input_Tokens": cb.input_tokens,
                    "Output_Tokens": cb.output_tokens
                })
                with open(checkpoint_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=4)
                    
        time.sleep(1.0)

    # Controlli di sicurezza finale prima del calcolo
    if not results:
        print("\n⚠️ Nessun risultato elaborato. Impossibile calcolare le metriche.")
        sys.exit(1)

    df = pd.DataFrame(results)
    
    if 'Is_Correct' not in df.columns:
        print(f"\n❌ ERRORE CRITICO: Colonna 'Is_Correct' mancante nei risultati! Colonne trovate: {df.columns}")
        sys.exit(1)
        
    df.to_csv(csv_filename, index=False)
    
    accuracy = (df['Is_Correct'].sum() / len(df)) * 100
    print(f"\n{'='*50}\n📊 RISULTATI BENCHMARK ISOLATO {hop_level.upper()}")
    print(f"Hits@1 (Accuracy): {accuracy:.2f}%")
    print(f"Costo Totale Test: ${df['Total_Cost_USD'].sum():.5f}")
    print(f"Latenza Media: {df['Latency_sec'].mean():.2f}s")
    print(f"Dati esportati in: {csv_filename}\n{'='*50}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hop", type=str, choices=["1-hop", "2-hop", "3-hop"], default="1-hop", help="Complessità")
    parser.add_argument("--size", type=int, default=300, help="Dimensione campione")
    args = parser.parse_args()
    
    run_isolated_graph_evaluation(hop_level=args.hop, sample_size=args.size)