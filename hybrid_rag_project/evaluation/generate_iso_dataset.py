import os
import sys
import json
import re
import random
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from tqdm import tqdm

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
POSTGRES_URI = os.getenv("POSTGRES_URI")
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

def get_random_movies_context(engine, limit=7):
    """Estrae film casuali con annessi registi e attori per ancorare la generazione dell'LLM."""
    query = f"""
        SELECT m.title, m.release_year, m.budget, m.revenue, m.overview,
               (SELECT p.name FROM iso_relationships r JOIN iso_people p ON r.person_id = p.id WHERE r.movie_id = m.id AND r.relation_type = 'DIRECTED' LIMIT 1) as director,
               (SELECT string_agg(p.name, ', ') FROM iso_relationships r JOIN iso_people p ON r.person_id = p.id WHERE r.movie_id = m.id AND r.relation_type = 'ACTED_IN') as actors
        FROM iso_movies m
        ORDER BY RANDOM() LIMIT {limit};
    """
    df = pd.read_sql(query, engine)
    context = ""
    for _, row in df.iterrows():
        context += f"- Title: {row['title']} ({row['release_year']}) | Budget: ${row['budget']} | Revenue: ${row['revenue']}\n"
        context += f"  Director: {row['director']} | Actors: {row['actors']}\n"
        context += f"  Plot: {row['overview'][:250]}...\n\n"
    return context

def build_dataset():
    print("🚀 Inizio generazione Dataset Isomorfo tramite AWS Bedrock Mantle (Qwen 480B)...")
    engine = create_engine(POSTGRES_URI)
    
    # Configurazione LLM tramite Mantle
    aws_api_key = os.getenv("AWS_MANTLE_API_KEY")
    aws_region = os.getenv("AWS_MANTLE_REGION", "us-east-1")
    
    llm = ChatOpenAI(
        model="qwen.qwen3-coder-480b-a35b-instruct",
        temperature=0.7,
        api_key=aws_api_key,
        base_url=f"https://bedrock-mantle.{aws_region}.api.aws/v1",
        max_tokens=3000
    )
    
    categories = ["sql", "graph", "vector", "multi", "no_retrieval"]
    category_instructions = {
        "sql": "Generate questions requiring math, aggregations (MAX, MIN, AVG), counts, or filtering by year/budget/revenue. NEVER mention tables or rows.",
        "graph": "Generate questions requiring relationship traversal: finding actors who worked with specific directors, co-stars, or listing movies directed by someone. NEVER use words like node, edge, or graph.",
        "vector": "Generate questions describing the plot, themes, or concepts of the movie without using exact names, relying on semantic search.",
        "multi": "Generate complex questions requiring BOTH movie facts (plot/director) AND numerical facts (budget/revenue) in the same query.",
        "no_retrieval": "Generate conversational queries, general cinema definitions, or greetings that DO NOT require searching a database."
    }
    
    train_per_intent = 50
    test_per_intent = 20
    total_per_intent = train_per_intent + test_per_intent # 70 totali per classe
    batch_size = 10 # Generiamo 10 domande per ciclo
    
    train_set = []
    test_set = []
    
    for category in categories:
        print(f"\nGenerazione domande per la categoria: {category.upper()}")
        instruction = category_instructions[category]
        pbar = tqdm(total=total_per_intent)
        
        intent_questions = []
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert Data Engineering assistant creating a benchmark dataset for a RAG system.
Generate EXACTLY {num_questions} completely unique questions IN ENGLISH for the category: '{category}'.
Category description: {instruction}

If the category is NOT 'no_retrieval', you MUST base your questions ONLY on the provided Context Data below. Do not invent movies.
Context Data:
{context}

MANDATORY OUTPUT FORMAT:
[
  {{"query": "Question text 1", "expected_route": "{category}"}}
]
"""),
            ("user", "Generate the JSON array with exactly {num_questions} questions.")
        ])
        
        chain = prompt | llm
        
        while len(intent_questions) < total_per_intent:
            # Calcoliamo quante domande mancano per finire la categoria
            remaining = total_per_intent - len(intent_questions)
            current_batch = min(batch_size, remaining)
            
            context = get_random_movies_context(engine, limit=7)
            
            try:
                response = chain.invoke({
                    "category": category, 
                    "instruction": instruction, 
                    "num_questions": current_batch,
                    "context": context
                })
                
                # Parsing antiproiettile con regex
                match = re.search(r'\[.*\]', response.content.strip(), re.DOTALL)
                queries_list = json.loads(match.group(0)) if match else json.loads(response.content.strip())
                
                for q in queries_list:
                    if len(intent_questions) < total_per_intent:
                        intent_questions.append(q)
                        pbar.update(1)
            except Exception as e:
                # In caso di formato errato, riprova al ciclo successivo
                pass
                
        pbar.close()
        
        # Split Stratificato
        train_set.extend(intent_questions[:train_per_intent])
        test_set.extend(intent_questions[train_per_intent:total_per_intent])
        
    random.shuffle(train_set)
    random.shuffle(test_set)
    
    with open('../data/iso_train_set.json', 'w', encoding='utf-8') as f:
        json.dump(train_set, f, indent=4, ensure_ascii=False)
    with open('../data/iso_test_set.json', 'w', encoding='utf-8') as f:
        json.dump(test_set, f, indent=4, ensure_ascii=False)
        
    print(f"\n✅ Generazione completata con split stratificato esatto!")
    print(f" -> Train Set (SFT): {len(train_set)} domande (50 per classe) salvate in 'data/iso_train_set.json'")
    print(f" -> Test Set (Eval): {len(test_set)} domande (20 per classe) salvate in 'data/iso_test_set.json'")

if __name__ == "__main__":
    build_dataset()