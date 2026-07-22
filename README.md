# Enterprise AI Knowledge Operating System (AI-KOS)

AI-KOS is a secure, enterprise-grade Agentic RAG platform designed to allow authenticated users to upload PDF documents and ask grounded questions with source citations, hybrid retrieval, Upstash Redis caching, corrective RAG (CRAG) web fallbacks, and Self-RAG response validations.

This repository contains the complete, production-ready implementation of the AI-KOS platform.

---

## 1. Project Overview & Architecture

AI-KOS strictly follows **Clean Architecture** patterns. Concerns are segregated into modular decoupled tiers (entities, repository contracts, service layers, and routing endpoints) to support future scalability and simple platform migrations.

### System Workflow Diagram
```mermaid
graph TD
    user[Client Streamlit App] -->|HTTPS Post /chat| API[FastAPI Gatekeeper]
    API -->|JWT Authentication| Auth[Supabase Auth Module]
    API -->|Sliding Window check| Limit[Redis Rate Limiter]
    API -->|Sanitization/Normalizing| Sec[Input Security Pipeline]
    
    subgraph Cognitive RAG LangGraph State Machine
        Sec -->|Run Workflow| Graph[LangGraph Orchestrator]
        Graph -->|Query Hash Check| Cache1[(Answer Cache)]
        Cache1 -->|Cache Miss| EmbedCache[(Embedding Cache)]
        EmbedCache -->|Refine Query| HyDE[HyDE Node]
        HyDE -->|Query Vectors| Retrieval[Hybrid Retrieval Node]
        
        subgraph Hybrid Search Engine
            Retrieval -->|Dense Similarity| Dense[(ChromaDB Vector DB)]
            Retrieval -->|Sparse Token Match| Sparse[BM25 Sparse search]
            Dense --> Blending[RRF rank merge]
            Sparse --> Blending
        end
        
        Blending -->|Re-rank candidates| CE[Cross-Encoder Reranker]
        CE -->|Grade relevance| CRAG[Corrective RAG Node]
        CRAG -->|Confidence < 0.70| Web[Tavily Search API Web Fallback]
        CRAG -->|Tag formatting| Spot[Spotlighting Node]
        Spot -->|Inference generation| LLM[LLM Generation Node]
        LLM -->|Groundedness checks| SelfRAG[Self-RAG Evaluator Node]
        
        SelfRAG -->|Failed score < 0.80| LLM
        SelfRAG -->|Passed score >= 0.80| OutputSec[Output Security Pipeline]
    end
    
    OutputSec -->|Sanitized JSON| Cache2[(Answer Cache Set)]
    Cache2 -->|FastAPI Response| user
```

---

## 2. Technical Stack Choices

The core technologies utilized are selected to satisfy enterprise requirements:
- **Core API Frame**: FastAPI, Pydantic (v2)
- **UI Portal**: Streamlit Dashboard UI Console (Dark Mode themed)
- **Identity & Storage Management**: Supabase (PostgreSQL metadata & JWT validation)
- **Vector Database**: ChromaDB (Semantic dense storage)
- **Caching & Rate Limiting**: Redis (Upstash) serving sliding windows, embedding caches, and answer caches.
- **Cognitive Workflows**: LangGraph (Stateful cyclic graph orchestration)
- **Core RAG Parsing**: LlamaIndex `SimpleDirectoryReader`, `SentenceSplitter` (chunk size 512, overlap 80), and OpenAI `text-embedding-3-small` / `gpt-4o-mini` APIs.
- **Web Fallback Search**: Tavily Search API.

---

## 3. How Core Search Engines Work

### A. Hybrid Search & RRF
Hybrid retrieval ensures high-recall semantic lookups without losing precise keyword alignments:
1. **Dense Search**: Matches queries against ChromaDB embeddings (Top 50 results).
2. **BM25 Search**: Matches lexical tokens against the document space (Top 50 results).
3. **RRF Blending**: Blends search lists using Reciprocal Rank Fusion ($k=60$). RRF assigns rank scores dynamically:
   $$RRF\_Score(d) = \sum_{m \in M} \frac{1}{60 + r_m(d)}$$
4. **Cross-Encoder Reranker**: Evaluates candidate alignments using `BAAI/bge-reranker-base` to output a filtered Top 10 subset.

### B. Corrective RAG (CRAG)
CRAG dynamically audits context quality. The `CRAGService` grades context relevance:
- **Relevance $\ge 0.70$**: Bypasses external calls to secure data privacy.
- **Relevance $< 0.70$**: Automatically queries Tavily Search API to capture web context, blending online search snippets with local documents to prevent system hallucinations.

### C. Self-RAG Response Validation
Evaluates generated outputs against three criteria:
- **Groundedness**: Ensure all answer statements are supported by contexts.
- **Relevance**: Ensure answers address the user's question.
- **Completeness**: Ensure all components of the query are resolved.

If any score drops below the $0.80$ quality threshold, the LangGraph loop redirects control back to the generator node for a retry (up to 2 times).

---

## 4. Folder Structure & Module Layout

```text
capstone-project/
├── backend/
│   ├── api/
│   │   ├── endpoints/       # API Routes (chat, documents upload, observability)
│   │   ├── dependencies.py  # Dependency injection providers
│   │   ├── exceptions.py    # Error handling registry
│   │   └── middleware.py    # CORS, timing, and rate limiter middleware mounts
│   ├── cache/
│   │   ├── embedding_cache.py # SHA256 embedding caches
│   │   └── answer_cache.py    # 1-hour TTL RAG response caches
│   ├── config/
│   │   ├── settings.py      # Pydantic environment configurations
│   │   └── logging_config.py# Structured logging setups
│   ├── database/
│   │   ├── models.py        # SQLAlchemy models (Document registry)
│   │   └── base.py          # Relational declarative metadata base
│   ├── graph/
│   │   ├── nodes/           # Node execution modules (validation, RAG)
│   │   ├── builder.py       # LangGraph StateGraph compiled checkpointers
│   │   └── state.py         # GraphState TypedDict schemas
│   ├── security/
│   │   ├── auth.py          # Supabase JWT decoders
│   │   ├── rate_limiter.py  # Upstash Redis token bucket limiters
│   │   ├── output_security.py # Post-generation safety reviews
│   │   └── pii/             # PII scanner redactions
│   └── services/            # Chunking, embedding, ingestion services
├── frontend/
│   └── app.py               # Streamlit Dashboard UI app
├── docker-compose.yml       # Production-ready orchestration
├── Dockerfile               # Multi-stage image build setup
└── README.md                # This manual
```

---

## 5. API Documentation

| Endpoint | Method | Security | Description |
|---|---|---|---|
| `/auth/login` | POST | None | Bypasses local checks to yield mock JWT access tokens. |
| `/query` | POST | None | Inbound pipeline validator testing query normalizations. |
| `/chat` | POST | JWT + Limit | Primary chat agent pipeline invoking the LangGraph workflow. |
| `/documents/upload` | POST | JWT | Uploads PDF documents, runs splitters, embeddings, and save metrics. |
| `/documents` | GET | JWT | Lists document records metadata. |
| `/documents/{id}` | GET | JWT | Returns metadata for a single document ID. |
| `/documents/{id}` | DELETE | JWT | Purges database logs, local files, and Chroma vectors. |
| `/health/liveness` | GET | None | Readiness liveness checks validating API status. |
| `/health/readiness`| GET | None | Deep verification of database/caching connectivity status. |
| `/health/metrics` | GET | None | Resource usage tracking and cache ratio metrics. |

---

## 6. How to Run Locally

### Quick Start (One Command)
Run the automated dev launcher in **PowerShell** to start both Backend and Frontend servers concurrently:
```powershell
.\run-dev.ps1
```
- **Streamlit Frontend App**: [http://localhost:8501](http://localhost:8501)
- **FastAPI Backend Server**: [http://localhost:8000](http://localhost:8000)
- **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

### Step-by-Step Manual Setup
1. Copy environment configurations:
   ```bash
   cp .env.example .env
   ```
2. Activate virtual environment & install requirements:
   ```powershell
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Start the FastAPI Backend Server:
   ```powershell
   .venv\Scripts\python -m backend.main
   ```
4. Start the Streamlit Dashboard App in a second terminal:
   ```powershell
   .venv\Scripts\streamlit run frontend/app.py
   ```

### Running with Docker Compose
To compile and launch the complete stack including FastAPI, Streamlit, PostgreSQL, Redis, and ChromaDB:
```bash
docker compose up --build -d
```

---

## 7. How to Test

Run the complete suite of 36 unit, integration, security, and schema validation tests:
```bash
.venv\Scripts\python -m pytest backend/tests/ -v
```
