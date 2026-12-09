import pandas as pd
import json
import re
import time
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Il top-tier assoluto per fare da Giudice e garantire metriche rigorose
JUDGE_MODEL = "qwen.qwen3-coder-480b-a35b-instruct" 
CSV_INPUT_PATH = "eval_results_isobaseupdate.csv"
CSV_OUTPUT_PATH = "rag_metrics_results_isobaseupdate.csv"

def get_judge_llm():
    aws_api_key = os.getenv("AWS_MANTLE_API_KEY")
    aws_region = os.getenv("AWS_MANTLE_REGION", "us-east-1")
    
    if not aws_api_key:
        raise ValueError("AWS_MANTLE_API_KEY mancante nel file .env!")
        
    return ChatOpenAI(
        model=JUDGE_MODEL,
        temperature=0.0,
        api_key=aws_api_key,
        base_url=f"https://bedrock-mantle.{aws_region}.api.aws/v1",
        max_retries=2
    )

def evaluate_rag_metrics():
    print(f"⚖️ Avvio LLM-as-a-Judge ({JUDGE_MODEL}) su {CSV_INPUT_PATH}...")
    
    if os.path.exists(CSV_OUTPUT_PATH):
        print(f"📂 Trovato salvataggio precedente in {CSV_OUTPUT_PATH}. Ripresa dell'elaborazione...")
        df = pd.read_csv(CSV_OUTPUT_PATH)
    else:
        df = pd.read_csv(CSV_INPUT_PATH)
        df = df[df['Final_Answer'].notna() & (df['Final_Answer'] != "Errore di sistema")]
        df['Relevance_Score'] = pd.NA
        df['Fluency_Score'] = pd.NA
        df['Faithfulness_Score'] = pd.NA

    llm = get_judge_llm()
    
    eval_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an impartial and rigorous expert evaluator for a Medical RAG system. 
You will receive a User Question, the Raw Context extracted from databases, and the AI's Final Answer.

Evaluate the answer on three metrics, scoring from 1 to 5:
1. Relevance (1-5): Does the answer directly and completely address the user's question? CRITICAL RULE: If the AI explicitly states that the context does not contain the answer, or refuses to answer because of missing data, YOU MUST SCORE RELEVANCE AS 1.
2. Fluency (1-5): Is the language natural, grammatically correct, and free of system artifacts (e.g., JSON brackets, Python code)?
3. Faithfulness (1-5): Is the information in the answer STRICTLY supported by the provided Context? If the AI invents information, drugs, or numbers not present in the context, score 1.

OUTPUT FORMAT:
You MUST output strictly a valid JSON object and nothing else. No markdown, no explanations.
Example:
{{"relevance": 4, "fluency": 5, "faithfulness": 5}}"""),
        ("user", "Question: {question}\n\nContext: {context}\n\nAI Answer: {answer}")
    ])
    
    chain = eval_prompt | llm
    
    for index, row in df.iterrows():
        if pd.notna(row.get('Relevance_Score')) and pd.notna(row.get('Faithfulness_Score')):
            continue
            
        question = row['Query']
        answer = row['Final_Answer']
        context = str(row['Context'])
        
        print(f"\nValutazione Query [{index+1}/{len(df)}]: {question[:40]}...")
        
        success = False
        attempts = 0
        
        while not success and attempts < 3:
            try:
                response = chain.invoke({"question": question, "context": context, "answer": answer})
                content = response.content.strip()
                
                match = re.search(r'\{.*\}', content, re.DOTALL)
                if match:
                    content = match.group(0)
                    
                scores = json.loads(content)
                
                df.at[index, 'Relevance_Score'] = float(scores.get('relevance', 0))
                df.at[index, 'Fluency_Score'] = float(scores.get('fluency', 0))
                df.at[index, 'Faithfulness_Score'] = float(scores.get('faithfulness', 0))
                
                print(f" -> Relevance: {scores.get('relevance')}/5 | Fluency: {scores.get('fluency')}/5 | Faithfulness: {scores.get('faithfulness')}/5")
                success = True
                
                df.to_csv(CSV_OUTPUT_PATH, index=False)
                
            except Exception as e:
                error_msg = str(e).lower()
                attempts += 1
                if "rate limit" in error_msg or "429" in error_msg:
                    print(f" -> ⚠️ Rate limit raggiunto. Pausa di 60 sec (Tentativo {attempts}/3)...")
                    time.sleep(60)
                else:
                    print(f" -> ⚠️ Errore critico JSON/API: {e}. Riprovo tra 5 sec...")
                    time.sleep(5)
                    
        if not success:
            print(f" ❌ Fallimento definitivo per la query {index+1}. Verrà saltata per ora.")
            
    print(f"\n{'='*50}")
    print(f"📊 RISULTATI MEDI RAG ({JUDGE_MODEL})")
    print(f"Relevance:    {df['Relevance_Score'].mean():.2f} / 5")
    print(f"Fluency:      {df['Fluency_Score'].mean():.2f} / 5")
    print(f"Faithfulness: {df['Faithfulness_Score'].mean():.2f} / 5")
    print(f"File salvato in: {CSV_OUTPUT_PATH}")
    print(f"{'='*50}")

if __name__ == "__main__":
    evaluate_rag_metrics()