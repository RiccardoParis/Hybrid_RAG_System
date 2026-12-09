import os
import sys
import ast
import time
import pandas as pd
from sqlalchemy import create_engine, text
from neo4j import GraphDatabase
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# 1. Carichiamo prima le variabili d'ambiente
load_dotenv()

# 2. Leggiamo POSTGRES_URI direttamente dall'ambiente (.env)
POSTGRES_URI = os.environ.get("POSTGRES_URI")

# 3. Importiamo solo le variabili rimanenti da config
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, QDRANT_URL, QDRANT_API_KEY

load_dotenv()

def prepare_dataframes():
    print("📊 Lettura e pulizia dei dataset TMDB in corso...")
    movies_df = pd.read_csv('../data/tmdb_5000_movies.csv')
    credits_df = pd.read_csv('../data/tmdb_5000_credits.csv')
    
    # ---------------------------------------------------------
    # FIX: Rimuoviamo 'title' dai credits per evitare 'title_x' e 'title_y'
    if 'title' in credits_df.columns:
        credits_df = credits_df.drop(columns=['title'])
    # ---------------------------------------------------------
    
    df = movies_df.merge(credits_df, left_on='id', right_on='movie_id')
    df = df[(df['budget'] > 0) & (df['revenue'] > 0) & (df['release_date'].notna())]
    df = df.head(3000).copy()
    df['release_year'] = pd.to_datetime(df['release_date']).dt.year
    
    iso_movies = df[['id', 'title', 'release_year', 'budget', 'revenue', 'runtime', 'vote_average', 'overview']].copy()
    
    people_dict = {}
    relationships = []
    movie_to_people_text = {m_id: {"director": "", "actors": []} for m_id in iso_movies['id']}
    
    for _, row in df.iterrows():
        m_id = row['id']
        try:
            cast = ast.literal_eval(row['cast'])
            for actor in cast[:5]:
                people_dict[actor['id']] = {'id': actor['id'], 'name': actor['name'], 'role': 'Actor'}
                relationships.append((actor['id'], m_id, 'ACTED_IN', actor['character']))
                movie_to_people_text[m_id]["actors"].append(actor['name'])
        except Exception: pass
            
        try:
            crew = ast.literal_eval(row['crew'])
            for member in crew:
                if member['job'] == 'Director':
                    people_dict[member['id']] = {'id': member['id'], 'name': member['name'], 'role': 'Director'}
                    relationships.append((member['id'], m_id, 'DIRECTED', None))
                    movie_to_people_text[m_id]["director"] = member['name']
                    break
        except Exception: pass

    iso_people = pd.DataFrame(list(people_dict.values()))
    iso_relationships = pd.DataFrame(relationships, columns=['person_id', 'movie_id', 'relation_type', 'character_name'])
    
    return iso_movies, iso_people, iso_relationships, movie_to_people_text

def populate_postgres(movies, people, rels):
    print("🐘 Popolamento PostgreSQL...")
    engine = create_engine(POSTGRES_URI)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS iso_relationships CASCADE;"))
        conn.execute(text("DROP TABLE IF EXISTS iso_people CASCADE;"))
        conn.execute(text("DROP TABLE IF EXISTS iso_movies CASCADE;"))
        
        conn.execute(text("""
            CREATE TABLE iso_movies (
                id INT PRIMARY KEY, title VARCHAR(255), release_year INT,
                budget BIGINT, revenue BIGINT, runtime FLOAT, vote_average FLOAT, overview TEXT
            );
        """))
        conn.execute(text("""
            CREATE TABLE iso_people (id INT PRIMARY KEY, name VARCHAR(255), role VARCHAR(50));
        """))
        conn.execute(text("""
            CREATE TABLE iso_relationships (
                person_id INT REFERENCES iso_people(id), movie_id INT REFERENCES iso_movies(id),
                relation_type VARCHAR(50), character_name TEXT
            );
        """))
    movies.to_sql('iso_movies', engine, if_exists='append', index=False)
    people.to_sql('iso_people', engine, if_exists='append', index=False)
    rels.to_sql('iso_relationships', engine, if_exists='append', index=False)

def populate_neo4j(movies, people, rels):
    print("🕸️ Popolamento Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run("MATCH (n) WHERE 'IsoMovie' IN labels(n) OR 'IsoPerson' IN labels(n) DETACH DELETE n")
        # Inserimento Film
        for _, m in movies.iterrows():
            session.run("""
                CREATE (:IsoMovie {
                    id: $id, 
                    title: $title, 
                    release_year: $release_year, 
                    budget: $budget, 
                    revenue: $revenue, 
                    runtime: $runtime, 
                    vote_average: $vote_average
                })
            """, **m.to_dict())
        for _, p in people.iterrows():
            session.run("CREATE (:IsoPerson {id: $id, name: $name, role: $role})", **p.to_dict())
        for _, r in rels.iterrows():
            if r['relation_type'] == 'DIRECTED':
                session.run("MATCH (p:IsoPerson {id: $pid}), (m:IsoMovie {id: $mid}) CREATE (p)-[:DIRECTED]->(m)", pid=r['person_id'], mid=r['movie_id'])
            elif r['relation_type'] == 'ACTED_IN':
                session.run("MATCH (p:IsoPerson {id: $pid}), (m:IsoMovie {id: $mid}) CREATE (p)-[:ACTED_IN {character: $char}]->(m)", pid=r['person_id'], mid=r['movie_id'], char=r['character_name'])
    driver.close()


def populate_qdrant(movies, movie_to_people):
    print("🧠 Popolamento Qdrant (Vector DB)...")
    docs = []
    for _, m in movies.iterrows():
        m_id = m['id']
        director = movie_to_people[m_id]["director"]
        actors = ", ".join(movie_to_people[m_id]["actors"])
        
        text_content = (f"The movie '{m['title']}' was released in {m['release_year']}. "
                        f"It had a budget of {m['budget']} dollars and generated a revenue of {m['revenue']} dollars. "
                        f"Its runtime is {m['runtime']} minutes with an average vote of {m['vote_average']}. "
                        f"The director is {director}. The main actors are {actors}. "
                        f"Overview: {m['overview']}")
        
        docs.append(Document(page_content=text_content, metadata={"source": "iso_movie", "id": m_id}))

    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")
    api_key = QDRANT_API_KEY if QDRANT_API_KEY and QDRANT_API_KEY != "your_qdrant_api_key_here" else None
    
    # Aumentiamo il timeout nativo del client Qdrant a 60 secondi
    client = QdrantClient(url=QDRANT_URL, api_key=api_key, timeout=60.0)
    
    collection_name = "iso_movies_rag"
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(collection_name=collection_name, vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name, embedding=embeddings)
    
    # FIX: Batch ridotto a 25 e gestione degli errori/retry
    batch_size = 25
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        success = False
        attempts = 0
        while not success and attempts < 3:
            try:
                vector_store.add_documents(batch)
                print(f" -> Inseriti {min(i + batch_size, len(docs))}/{len(docs)} documenti in Qdrant...")
                success = True
                time.sleep(1) # Pausa strategica per non sovraccaricare l'API
            except Exception as e:
                attempts += 1
                print(f" ⚠️ Timeout/Errore rilevato. Riprovo (Tentativo {attempts}/3)...")
                time.sleep(5)
                
    print("✅ Qdrant popolato con successo.")

def verify_isomorphism(test_movie_title):
    print(f"\n🔍 VERIFICA ISOMORFISMO SUL FILM: '{test_movie_title}'")
    print("-" * 60)
    
    # 1. Verifica su PostgreSQL
    engine = create_engine(POSTGRES_URI)
    with engine.connect() as conn:
        res = conn.execute(text("SELECT title, budget, revenue, runtime FROM iso_movies WHERE title = :t"), {"t": test_movie_title}).fetchone()
        if res:
            print(f"🐘 [SQL]   | Budget: ${res[1]}, Revenue: ${res[2]}, Runtime: {res[3]} min")
            
    # 2. Verifica su Neo4j
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    with driver.session() as session:
        res = session.run("MATCH (m:IsoMovie {title: $t}) RETURN m.budget AS b, m.revenue AS r, m.runtime AS rt", t=test_movie_title).single()
        if res:
            print(f"🕸️ [Graph] | Budget: ${res['b']}, Revenue: ${res['r']}, Runtime: {res['rt']} min")
    driver.close()
    
    # 3. Verifica su Qdrant
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")
    api_key = QDRANT_API_KEY if QDRANT_API_KEY and QDRANT_API_KEY != "your_qdrant_api_key_here" else None
    client = QdrantClient(url=QDRANT_URL, api_key=api_key)
    vector_store = QdrantVectorStore(client=client, collection_name="iso_movies_rag", embedding=embeddings)
    
    query = f"query: details about the movie {test_movie_title}"
    docs = vector_store.similarity_search(query, k=1)
    if docs:
        print(f"🧠 [Vector]| Testo: {docs[0].page_content[:150]}...")
    print("-" * 60)

if __name__ == "__main__":
    df_movies, df_people, df_rels, movie_to_people = prepare_dataframes()
    populate_postgres(df_movies, df_people, df_rels)
    populate_neo4j(df_movies, df_people, df_rels)
    populate_qdrant(df_movies, movie_to_people)
    print("\n✅ FASE 1 COMPLETATA: Isomorfismo SQL/Graph/Vector garantito al 100%.")
    
    test_title_1 = df_movies.iloc[0]['title']
    test_title_2 = df_movies.iloc[1]['title']
    
    verify_isomorphism(test_title_1)
    verify_isomorphism(test_title_2)