import os
import time
import requests
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Configurazione del mapping semantico per isolare i nodi
# In WikiMovies, il soggetto (head) è sempre un Film (MetaMovie).
# L'oggetto (tail) dipende dalla relazione.
RELATION_MAP = {
    "directed_by": "MetaPerson",
    "written_by": "MetaPerson",
    "starred_actors": "MetaPerson",
    "has_genre": "MetaGenre",
    "in_language": "MetaLanguage",
    "release_year": "MetaYear",
    "has_tags": "MetaTag"
}

METAQA_KB_URL = "https://raw.githubusercontent.com/yuyuz/MetaQA/master/kb.txt"
KB_FILE_PATH = "data/metaqa_kb.txt"

import sys

def download_kb():
    """Verifica la presenza del knowledge graph locale."""
    os.makedirs(os.path.dirname(KB_FILE_PATH), exist_ok=True)
    if not os.path.exists(KB_FILE_PATH):
        print(f"❌ File non trovato in: {KB_FILE_PATH}")
        print("Scaricare l'archivio manualmente da: https://goo.gl/f3AmcY")
        print("Estrarre il file 'kb.txt' e posizionarlo in 'data/metaqa_kb.txt'.")
        sys.exit(1)
    else:
        print("✅ File metaqa_kb.txt trovato localmente.")

def create_constraints(driver):
    """Crea vincoli di unicità (indici) per velocizzare i MERGE ed evitare duplicati."""
    print("Costruzione degli indici (Constraints)...")
    labels = ["MetaMovie", "MetaPerson", "MetaGenre", "MetaLanguage", "MetaYear", "MetaTag"]
    with driver.session() as session:
        for label in labels:
            query = f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE"
            session.run(query)

def ingest_data(driver):
    """Esegue il parsing delle triple e l'inserimento batch via UNWIND."""
    print("Lettura del file e preparazione dei batch...")
    
    # Inizializza i batch vuoti per ogni tipo di relazione
    batches = {rel: [] for rel in RELATION_MAP.keys()}
    
    with open(KB_FILE_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) == 3:
                head, rel, tail = parts
                if rel in batches:
                    batches[rel].append({"movie": head, "target": tail})
    
    with driver.session() as session:
        for rel, data in batches.items():
            if not data:
                continue
                
            target_label = RELATION_MAP[rel]
            print(f"🔄 Inserimento di {len(data)} relazioni [{rel}] verso i nodi [{target_label}]...")
            
            # Query ottimizzata con UNWIND per ingestione massiva
            cypher_query = f"""
            UNWIND $batch AS row
            MERGE (m:MetaMovie {{name: row.movie}})
            MERGE (t:{target_label} {{name: row.target}})
            MERGE (m)-[:{rel.upper()}]->(t)
            """
            
            session.run(cypher_query, batch=data)

def main():
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    
    download_kb()
    
    print(f"\nConnessione a Neo4j ({uri})...")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    
    try:
        start_time = time.time()
        create_constraints(driver)
        ingest_data(driver)
        elapsed = time.time() - start_time
        print(f"\n✅ Grafo di test MetaQA popolato con successo in {elapsed:.2f} secondi.")
    except Exception as e:
        print(f"\n❌ Errore durante l'ingestione: {e}")
    finally:
        driver.close()

if __name__ == "__main__":
    main()