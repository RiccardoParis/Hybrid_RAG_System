import os
import sys
import re
import json

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.schema_extractor import get_detailed_schemas

load_dotenv()

def regenerate_test_set():
    print("[Test Set Generator] 🚀 Generating the new Holdout Test Set (100 queries)...")
    schemas = get_detailed_schemas()
    
    aws_api_key = os.getenv("AWS_MANTLE_API_KEY")
    aws_region = os.getenv("AWS_MANTLE_REGION", "us-east-1")
    
    llm = ChatOpenAI(
        model="qwen.qwen3-coder-480b-a35b-instruct",
        temperature=0.7,
        api_key=aws_api_key,
        base_url=f"https://bedrock-mantle.{aws_region}.api.aws/v1",
        max_tokens=3000
    )
    
    categories = ['no_retrieval', 'vector', 'graph', 'sql', 'multi']
    all_queries = []
    QUESTIONS_PER_CATEGORY = 20
    
    category_instructions = {
        "no_retrieval": "CRITICAL: DO NOT USE ANY MEDICAL TERMS, DRUGS, OR CANCER REFERENCES. Generate strictly everyday small talk, weather, or basic IT questions.",
        "vector": "Discursive questions, rich in medical terms. CRITICAL: NEVER mention tables, graphs, databases, or counts.",
        "graph": "Questions exploring biological links. CRITICAL: NEVER use the words 'graph', 'node', 'edge', or 'network'.",
        "sql": "Purely quantitative and extractive questions. CRITICAL: NEVER use the words 'table', 'database', 'column', or 'row'.",
        "multi": "Highly multifaceted questions explicitly asking to calculate/extract numbers AND explain biological mechanisms."
    }
    
    for category in categories:
        print(f" -> Generating {QUESTIONS_PER_CATEGORY} queries for '{category}'...")
        instruction = category_instructions.get(category, "")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are generating a TEST SET for an Information Retrieval router.
Generate EXACTLY {num_questions} completely unique questions IN ENGLISH for the category: '{category}'.
Category description: {instruction}

MANDATORY OUTPUT FORMAT:
[
  {{"query": "Question text 1", "expected_route": "{category}"}}
]

AVAILABLE SCHEMAS:
[VECTOR] {vector_meta}
[GRAPH] {graph_meta}
[SQL] {sql_meta}
"""),
            ("user", "Generate the JSON array with exactly {num_questions} questions.")
        ])
        
        chain = prompt | llm
        
        try:
            response = chain.invoke({
                "category": category, 
                "instruction": instruction, 
                "num_questions": QUESTIONS_PER_CATEGORY,
                "vector_meta": schemas['vector'][:1000], 
                "graph_meta": schemas['graph'][:1000], 
                "sql_meta": schemas['sql'][:1000]
            })
            
            match = re.search(r'\[.*\]', response.content.strip(), re.DOTALL)
            queries_list = json.loads(match.group(0)) if match else json.loads(response.content.strip())
            all_queries.extend(queries_list)
        except Exception as e:
            print(f" ❌ Error generating category '{category}': {e}")

    file_path = os.path.join("data", "holdout_test_set.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(all_queries, f, indent=4, ensure_ascii=False)
        
    print(f"✅ New test set successfully saved to {file_path}! You can now run run_evaluation_cycle.py")

if __name__ == "__main__":
    regenerate_test_set()