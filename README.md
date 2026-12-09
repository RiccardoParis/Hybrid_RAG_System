# Hybrid RAG System: Integrating Vector, Graph, and Relational Retrieval with Dynamic Routing

**Master's Thesis in Computer Science and Engineering (Data Engineering Curriculum)**  
*Università degli Studi Roma Tre — Academic Year 2025/2026*  
**Author:** Riccardo Paris | **Supervisor:** Prof. Riccardo Torlone | **Co-supervisor:** Dr. Pasquale Leonardo Lazzaro

A modular, domain-agnostic **Hybrid Multi-Source Retrieval-Augmented Generation (RAG)** system that unifies unstructured vector search (**Qdrant**), topological property-graph traversal (**Neo4j**), and deterministic relational Table-Augmented Generation (**PostgreSQL**) under a stateful **LangGraph** orchestrator.

To avoid the token bloat and API overhead of exhaustive multi-store execution, a local CPU-executable **`distilroberta-base`** router—inspired by the Contextual Multi-Armed Bandit (MAB) framework—inspects incoming queries alongside compact schema metadata before any database is touched, dispatching each request to the leanest execution branch (`no_retrieval`, `vector`, `graph`, `sql`, or `multi`).

![Hybrid Multi-Source RAG Execution Architecture](assets/execution_flowchart.png)

---

## Key Architectural Highlights

- **Local Preemptive Routing (`distilroberta-base`):** Runs locally on standard consumer CPU hardware with an average forward-pass latency of **32.79 ms** and zero API token cost, using a truncation-safe query-first input state (`512` tokens).
- **SFT Initialization & Implemented Offline RL Loop:** Initialized via adversarially constrained Supervised Fine-Tuning (SFT) with 30% hard negatives. An offline Contextual MAB Reinforcement Learning trainer (`src/rl_trainer.py`) combining Human-in-the-Loop feedback, an automated fallback judge, and an asymmetric token penalty ($E = N_{\text{in}} + 3 N_{\text{out}}$) is fully implemented within the architecture; all empirical benchmarks reported in the thesis evaluate **SFT-trained routing policies** (with $\epsilon$-greedy exploration at $\epsilon = 0.1$ active during end-to-end runs).
- **Tri-Modal Retrieval Layer:**
  - **Vector (`Qdrant`):** Multilingual dense cosine similarity (`intfloat/multilingual-e5-base`, $k=4$) with an incremental LLM *Data Steward* generating dual-resolution metadata profiles.
  - **Graph (`Neo4j`):** Zero-shot, prompt-guided Text-to-Cypher with `return_direct=True` (eliminating redundant intermediate verbalization), fail-fast syntax handling, and zero-token deterministic `Graph Lookup` entity resolution.
  - **Relational (`PostgreSQL`):** Zero-shot, prompt-guided Table-Augmented Generation (TAG) via LCEL (`sample_rows_in_table_info=0`, `top_k=15`, and a 4,000-character runtime overflow cap).
- **Schema-Grounded Multi-Source Decomposition & Late Fusion:** Composite (`multi`) queries trigger dynamic schema escalation to split requests into source-specific natural language sub-questions executed concurrently in LangGraph, converging into a zero-temperature ($T=0.0$) tri-modal Late Fusion node.
- **Green AI Telemetry & HITL Dashboard:** Provider-agnostic token and cost accounting across **Groq Cloud** and **Amazon Bedrock (Mantle)** persisted in PostgreSQL (`rl_logs`), exposed through an interactive **Streamlit** dashboard supporting multi-modal file ingestion and routing feedback collection.

---

## Experimental Highlights

### 1. Isolated Structured Retrieval Validation (Zero-Shot `openai/gpt-oss-20b`)

| Benchmark | Branch | Metric | Result | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Spider-dev** (PostgreSQL) | Text-to-SQL | Execution Accuracy (EX) | **58.37%** | 380 / 651 PostgreSQL-compatible executable queries |
| **MetaQA** (1 / 2 / 3-hop) | Text-to-Cypher | Hits@1 (500 queries/split) | **97.0% / 88.4% / 73.0%** | Zero hallucinated non-empty returns; mean latency grows 4.45 s $\to$ 8.20 s |

### 2. End-to-End Benchmarks (Medical & Isomorphic TMDB)

- **Asymmetrical Late Fusion Scaling (Medical, Groq):** Keeping lightweight models on intermediate extraction and upgrading only the Late Fusion node to `gpt-oss-20b` established the Pareto optimum (**96.4% Relevance**, **81.0% Faithfulness**, **$0.014** total cost across 100 queries—30.0% cheaper than static `Vector-Only` at $0.020 and outperforming uniform scaling to larger models).
- **Enterprise Cloud Validation & Routing Cost Savings (Medical, AWS Bedrock):** Migrating to Amazon Bedrock cut average latency by **>71%** (12.19 s $\to$ 3.11–3.43 s). SFT-upgraded `distilroberta-base` reached **76.0%** routing accuracy on the adversarial holdout set (**75.0%** with compact schema metadata masked). Compared with `Always-Multi` ($0.154), preemptive routing reduced API cost by **36.4%–43.5%** (`Bedrock Plus` $0.098; `Bedrock Fusion` $0.087), while `Always-Multi` achieved higher reference-free Faithfulness (87.4%) and slightly lower latency (2.97 s).
- **Isomorphic Cinema Benchmark & Deterministic Audit (TMDB, AWS Bedrock):** Replicating 3,000 movies identically across PostgreSQL, Neo4j, and Qdrant yielded **94.0%** routing accuracy and **38.8% lower API cost** than `Always-Multi` ($0.079 vs. $0.129; 31.3% lower than `Vector-Only` at $0.115). Auditing **58 unique structured/composite queries** (18 deduplicated SQL, 20 Graph, 20 Multi-Source) against exact database ground truth exposed a critical blind spot in reference-free LLM-as-a-Judge scores:

| Configuration (TMDB Isomorphic) | API Cost ($) | Judge Rel. / Faith. (%) | SQL Factuality ($n=18$) | Graph Factuality ($n=20$) | Multi Factuality ($n=20$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vector-Only (Static RAG)** | 0.115 | **82.2 / 92.2** | 5.6% (1/18) | **85.0%** (17/20) | **85.0%** (17/20) |
| **Always-Multi (Exhaustive)** | 0.129 | 76.0 / 88.0 | **61.1%** (11/18) | 65.0% (13/20) | 80.0% (16/20) |
| **Dynamic Router (Ours)** | **0.079** | 65.4 / 78.0 | 55.6% (10/18) | 55.0% (11/20) | 70.0% (14/20) |

> *Key takeaway:* Preemptive routing cuts API costs by roughly **35–45%** relative to exhaustive multi-source execution and prevents the catastrophic numerical hallucinations of static vector search (**5.6% $\to$ 55.6%** on SQL aggregations), at the price of a moderate factual accuracy drop relative to `Always-Multi` driven primarily by zero-shot query translation errors.

---

## Repository Structure

```text
Hybrid_RAG_System/
├── assets/                                 # Architecture diagrams exported from thesis
├── README.md
└── hybrid_rag_project/
    ├── docker-compose.yml                  # Qdrant, Neo4j (+APOC), PostgreSQL (5433), pgAdmin (5055)
    ├── requirements.txt                    # Python dependencies
    ├── .env.example                        # Template for API keys and DB connection URIs
    ├── data/
    │   ├── holdout_test_set.json           # Medical 100-query holdout test set
    │   ├── iso_test_set.json               # Isomorphic TMDB 100-query holdout test set
    │   └── gold_standard_template.json     # Deterministic ground truth (58 unique queries)
    ├── src/
    │   ├── app.py                          # Interactive Streamlit dashboard (ingestion + HITL)
    │   ├── router.py                       # LangGraph StateGraph, decomposer, lookup, Late Fusion & telemetry
    │   ├── rl_router.py                    # DistilRoBERTa classifier & epsilon-greedy selection
    │   ├── sft_trainer.py                  # Supervised Fine-Tuning (SFT) pipeline
    │   ├── rl_trainer.py                   # Implemented offline Contextual MAB RL trainer
    │   ├── rl_logger.py                    # PostgreSQL telemetry persistence (rl_logs)
    │   ├── schema_extractor.py             # Live relational, graph & vector metadata introspection
    │   ├── vector_retriever.py             # Qdrant retriever + incremental Data Steward
    │   ├── graph_retriever.py              # Neo4j prompt-guided Text-to-Cypher (return_direct=True)
    │   ├── sql_retriever.py                # PostgreSQL prompt-guided TAG pipeline (LCEL)
    │   ├── ingest.py                       # Generic multi-modal ingestion utilities
    │   ├── medical_bulk_ingestion.py       # 3NF ClinicalTrials, Hetionet & PubMed bulk loader
    │   └── auto_warmup.py                  # Adversarial synthetic warmup dataset generator
    ├── scripts/data_collection/
    │   ├── extract_hetionet.py             # 2-hop Hetionet subgraph extraction
    │   ├── fetch_medical_api.py            # ClinicalTrials.gov v2 REST API fetcher
    │   └── fetch_pubmed_api.py             # NCBI PubMed E-utilities abstract fetcher
    └── evaluation/
        ├── infer_router_latency.py         # CPU-only DistilRoBERTa latency profiler
        ├── migrate_spider.py               # SQLite-to-PostgreSQL Spider migration tool
        ├── evaluate_spider.py              # Isolated Text-to-SQL benchmark (Spider-dev)
        ├── ingestion_metaqa_neo4j.py       # MetaQA KB batch loader for Neo4j
        ├── evaluate_metaqa.py              # Isolated 1/2/3-hop Text-to-Cypher benchmark (MetaQA)
        ├── populate_isofilm.py             # Strictly isomorphic TMDB ingestion (SQL/Neo4j/Qdrant)
        ├── generate_iso_dataset.py         # Stratified adversarial TMDB dataset generator
        ├── training_iso.py                 # Cross-domain SFT training on TMDB
        ├── run_evaluation_cycle.py         # End-to-end benchmark runner (supports --force_route)
        ├── rag_evaluator.py                # Reference-free LLM-as-a-Judge evaluator
        └── factuality_evaluator.py         # Deterministic gold-standard factuality audit
```
Setup & Installation
1. Clone and Install Dependencies
```Bash
git clone [https://github.com/RiccardoParis/Hybrid_RAG_System.git](https://github.com/RiccardoParis/Hybrid_RAG_System.git)
cd Hybrid_RAG_System/hybrid_rag_project
pip install -r requirements.txt
2. Configure Environment Variables
Copy .env.example to .env inside hybrid_rag_project/ and fill in your credentials (Groq and/or Amazon Bedrock Mantle endpoint):
```
```Bash
cp .env.example .env
3. Launch Containerized Persistence Stack
```
```Bash
docker compose up -d
```
This provisions:

Qdrant on ports 6333 (HTTP) and 6334 (gRPC)

Neo4j 5.19 (with APOC enabled) on ports 7474 (UI) and 7687 (Bolt)

PostgreSQL 15 on host port 5433 (5433 -> 5432)

pgAdmin 4 on host port 5055 (5055 -> 80)

4. Launch the Interactive Dashboard
```Bash
streamlit run src/app.py
```
Reproducing the Benchmarks
Isolated Component Validation
```Bash
# 1. Local CPU Router Latency Benchmark
python evaluation/infer_router_latency.py

# 2. Text-to-SQL on Spider-dev (place Spider files under data/spider/)
python evaluation/migrate_spider.py
python evaluation/evaluate_spider.py

# 3. Text-to-Cypher on MetaQA (1-hop, 2-hop, 3-hop)
python evaluation/ingestion_metaqa_neo4j.py
python evaluation/evaluate_metaqa.py
End-to-End Medical & Isomorphic TMDB Benchmarks
```
```Bash
# Medical data collection & 3NF/Graph/Vector ingestion
python scripts/data_collection/extract_hetionet.py
python scripts/data_collection/fetch_medical_api.py
python scripts/data_collection/fetch_pubmed_api.py
python src/medical_bulk_ingestion.py

# Train the local DistilRoBERTa router via SFT
python src/sft_trainer.py

# Run end-to-end evaluation (dynamic routing or static baselines)
python evaluation/run_evaluation_cycle.py --phase Dynamic
python evaluation/run_evaluation_cycle.py --phase VectorOnly --force_route vector
python evaluation/run_evaluation_cycle.py --phase AlwaysMulti --force_route multi

# Reference-free LLM-as-a-Judge scoring
python evaluation/rag_evaluator.py

# Isomorphic TMDB pipeline & deterministic factuality audit
python evaluation/populate_isofilm.py
python evaluation/generate_iso_dataset.py
python evaluation/training_iso.py
python evaluation/factuality_evaluator.py
```
