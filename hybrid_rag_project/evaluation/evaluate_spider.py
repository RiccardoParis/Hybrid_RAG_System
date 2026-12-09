import os
import sys
import json
import time
import re
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_classic.chains import create_sql_query_chain

# 1. IMPORTIAMO IL PROMPT DAL FILE CORRETTO
from src.sql_retriever import SQL_PROMPT_TEMPLATE

load_dotenv()

SPIDER_DB_URI = os.getenv("SPIDER_POSTGRES_URI", "postgresql://postgres:Password@127.0.0.1:5433/spider_eval")
SPIDER_DEV_JSON_PATH = "data/spider/dev.json" # Corretto il path relativo
CHECKPOINT_FILE = "spider_checkpoint.json"

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_checkpoint(data):
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(data, f, indent=4)

def normalize_query_for_em(query: str) -> str:
    """Rimuove spazi multipli e converte in minuscolo per un Exact Match robusto."""
    query = query.lower().strip()
    query = re.sub(r'\s+', ' ', query)
    if query.endswith(';'):
        query = query[:-1]
    return query.strip()

# 2. DEFINIAMO LA FUNZIONE DI PULIZIA DIRETTAMENTE QUI
def clean_sql_output(raw_response: str) -> str:
    """Pulisce la stringa generata dall'LLM rimuovendo eventuali markdown e commenti."""
    cleaned = raw_response.strip()
    if cleaned.startswith("```sql"):
        cleaned = cleaned[6:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    if "SQLQuery:" in cleaned: 
        cleaned = cleaned.split("SQLQuery:")[1].strip()
    return cleaned.strip()

def evaluate_spider():
    print("Avvio valutazione su Spider-dev con sistema di Checkpoint...")

    with open(SPIDER_DEV_JSON_PATH, 'r') as f:
        spider_data = json.load(f)
        
    checkpoint_data = load_checkpoint()
    
    pg_engine = create_engine(SPIDER_DB_URI)
    
    # 3. IMPOSTA IL MODELLO GPT-OSS-20B
    llm_sql = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)
    
    # 4. PREPARA IL TEMPLATE INIETTANDO TOP_K
    # Usiamo .partial() per valorizzare {top_k} in anticipo ed evitare KeyError
    final_prompt = SQL_PROMPT_TEMPLATE.partial(top_k=15)
    
    start_time = time.time()
    
    for idx, item in enumerate(spider_data):
        str_idx = str(idx)
        
        if str_idx in checkpoint_data and checkpoint_data[str_idx].get("status") != "RATE_LIMIT":
            continue
            
        db_id = item['db_id'].lower() 
        question = item['question']
        gold_query = item['query'] 
        
        time.sleep(1.5) 
        
        os.environ["POSTGRES_URI"] = SPIDER_DB_URI
        
        checkpoint_data[str_idx] = {"db_id": db_id, "status": "", "type": "", "em_match": False}
        
        # FASE 1: GENERAZIONE CON GESTIONE ROBUSTA DEI RATE LIMIT (MINUTO E GIORNO)
        max_retries = 5
        predicted_query = None
        rate_limit_persistent = False
        
        for attempt in range(max_retries):
            try:
                db = SQLDatabase(engine=pg_engine, schema=db_id, sample_rows_in_table_info=0)
                write_query = create_sql_query_chain(llm_sql, db, prompt=final_prompt)
                raw_response = write_query.invoke({"question": question})
                predicted_query = clean_sql_output(raw_response)
                
                if not predicted_query.lower().startswith("select"):
                    predicted_query = "SELECT " + predicted_query.lower().split("select", 1)[-1]
                
                # Successo: resettiamo il flag e usciamo dal retry
                rate_limit_persistent = False
                break 
                
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "rate_limit" in error_msg:
                    rate_limit_persistent = True
                    
                    # Groq a volte specifica se è un limite giornaliero nei messaggi di errore
                    if "per day" in error_msg or "daily" in error_msg:
                        print(f"\n[{idx+1}/{len(spider_data)}] 🛑 RATE LIMIT GIORNALIERO RAGGIUNTO! Spegnimento di sicurezza.")
                        checkpoint_data[str_idx]["status"] = "RATE_LIMIT"
                        save_checkpoint(checkpoint_data)
                        sys.exit(1)
                        
                    wait_time = 60  
                    print(f"[{idx+1}/{len(spider_data)}] ⏳ RATE LIMIT: Tetto al minuto raggiunto. Pausa {wait_time}s (Tentativo {attempt+1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"[{idx+1}/{len(spider_data)}] DB: {db_id} | ⚠️ ERRORE GENERAZIONE: {e}")
                    predicted_query = "ERROR"
                    break
        
        # CONTROLLO POST-RETRY: Se abbiamo esaurito i 5 tentativi e siamo ancora in Rate Limit
        if rate_limit_persistent and predicted_query is None:
             print(f"\n[{idx+1}/{len(spider_data)}] 🛑 Limite Rate persistente (probabile tetto giornaliero). Spegnimento di sicurezza.")
             checkpoint_data[str_idx]["status"] = "RATE_LIMIT"
             save_checkpoint(checkpoint_data)
             sys.exit(1)

        # Se abbiamo avuto un vero errore di generazione dell'LLM (non legato ai limiti API)
        if predicted_query == "ERROR" or predicted_query is None:
            checkpoint_data[str_idx]["status"] = "ERROR_LLM"
            checkpoint_data[str_idx]["type"] = "generation_error"
            save_checkpoint(checkpoint_data)
            continue
                
        # FASE 2: VALUTAZIONE EXACT MATCH (EM)
        norm_gold = normalize_query_for_em(gold_query)
        norm_pred = normalize_query_for_em(predicted_query)
        
        is_exact_match = (norm_gold == norm_pred)
        checkpoint_data[str_idx]["em_match"] = is_exact_match
        
        # FASE 3: VALUTAZIONE EXECUTION ACCURACY (EX)
        try:
            with pg_engine.connect() as conn:
                conn.execute(text(f"SET search_path TO {db_id};"))
                
                try:
                    gold_result = set(conn.execute(text(gold_query)).fetchall())
                except Exception as e_gold:
                    print(f"[{idx+1}/{len(spider_data)}] DB: {db_id} | ⚠️ CRASH GOLD QUERY (Ignorata per EX)")
                    checkpoint_data[str_idx]["status"] = "IGNORED"
                    checkpoint_data[str_idx]["type"] = "gold_crash"
                    save_checkpoint(checkpoint_data)
                    continue
                    
                try:
                    predicted_result = set(conn.execute(text(predicted_query)).fetchall())
                except Exception as e_pred:
                    em_icon = "🔵 EM" if is_exact_match else ""
                    print(f"[{idx+1}/{len(spider_data)}] DB: {db_id} | ❌ ERRATO SINTASSI LLM {em_icon}")
                    checkpoint_data[str_idx]["status"] = "ERROR_LLM"
                    checkpoint_data[str_idx]["type"] = "syntax_error"
                    save_checkpoint(checkpoint_data)
                    continue
                    
                em_icon = "🔵 EM" if is_exact_match else ""
                if gold_result == predicted_result:
                    print(f"[{idx+1}/{len(spider_data)}] DB: {db_id} | ✅ EX CORRETTO {em_icon}")
                    checkpoint_data[str_idx]["status"] = "CORRECT"
                    checkpoint_data[str_idx]["type"] = "match"
                else:
                    print(f"[{idx+1}/{len(spider_data)}] DB: {db_id} | ❌ EX ERRATO LOGICA {em_icon}")
                    checkpoint_data[str_idx]["status"] = "ERROR_LLM"
                    checkpoint_data[str_idx]["type"] = "logic_error"
                    
                save_checkpoint(checkpoint_data)
                
        except Exception as e:
            print(f"[{idx+1}/{len(spider_data)}] DB: {db_id} | ⚠️ ERRORE CONNESSIONE: {e}")
            checkpoint_data[str_idx]["status"] = "ERROR_CONN"
            checkpoint_data[str_idx]["type"] = "connection"
            save_checkpoint(checkpoint_data)
            
    # CALCOLO METRICHE FINALI DAL CHECKPOINT
    evaluatable_queries = 0
    correct_ex_queries = 0
    correct_em_queries = 0
    llm_errors = 0
    
    for key, data in checkpoint_data.items():
        if data["status"] == "IGNORED" or data["status"] == "RATE_LIMIT":
            continue
            
        evaluatable_queries += 1
        
        if data.get("em_match") == True:
            correct_em_queries += 1
            
        if data["status"] == "CORRECT":
            correct_ex_queries += 1
        elif data["status"] == "ERROR_LLM":
            llm_errors += 1

    if evaluatable_queries > 0:
        execution_accuracy = (correct_ex_queries / evaluatable_queries) * 100
        exact_match_accuracy = (correct_em_queries / evaluatable_queries) * 100
        
        print("\n" + "="*50)
        print("📊 RISULTATI VALUTAZIONE COMPLETA SPIDER-DEV")
        print("="*50)
        print(f"Domande valutate e compatibili: {evaluatable_queries}")
        print(f"Errori LLM (Sintassi/Logica/Generazione): {llm_errors}")
        print("-" * 50)
        print(f"Query Corrette (Exact Match): {correct_em_queries}")
        print(f"🎯 Exact Match Finale (EM): {exact_match_accuracy:.2f}%")
        print("-" * 50)
        print(f"Query Corrette (Execution): {correct_ex_queries}")
        print(f"🚀 Execution Accuracy Finale (EX): {execution_accuracy:.2f}%")
        print("="*50)

if __name__ == "__main__":
    evaluate_spider()