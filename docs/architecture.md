# Clean Architecture Blueprint

This document details the **Clean Architecture** patterns governing **AI-KOS**.

## Architecture Layers

```text
       +---------------------------------------------+
       |               INFRASTRUCTURE                |
       |  (Supabase, ChromaDB, Redis, Tavily, PDF)   |
       +----------------------++---------------------+
                              ||
                              \/
       +----------------------++---------------------+
       |                 INTERFACES                  |
       |     (FastAPI Endpoints, Streamlit UI)       |
       +----------------------++---------------------+
                              ||
                              \/
       +----------------------++---------------------+
       |             APPLICATION SERVICES            |
       |    (RAG Orchestration, Graph Workflows)     |
       +----------------------++---------------------+
                              ||
                              \/
       +----------------------++---------------------+
       |                 CORE DOMAIN                 |
       |      (Entities, Schemas, Repositories)      |
       +---------------------------------------------+
```

### 1. Core Domain Layer (Innermost)
- **Files**: `backend/models/`, `backend/schemas/`, repository interfaces (`backend/repositories/base_repository.py`)
- **Responsibility**: Contains enterprise business models, core data transfer contracts, and interface definitions.
- **Constraints**: **Strictly independent**. It must not import any modules from backend/api, services, or infrastructure.

### 2. Application Services Layer
- **Files**: `backend/services/`, `backend/graph/`, `backend/rag/`
- **Responsibility**: Houses orchestrators, use case flows, agent states, node transitions, search adapters, and chunking interfaces.
- **Constraints**: Depends only on the Core Domain. Interacts with infrastructure dependencies via abstract interfaces.

### 3. Interfaces Layer
- **Files**: `backend/api/`, `frontend/`
- **Responsibility**: Web servers, routers, API schemas, controllers, and Streamlit user views.
- **Constraints**: Interfaces receive HTTP requests, parse them, pass control to application services, and format responses.

### 4. Infrastructure Layer (Outermost)
- **Files**: `backend/database/`, `backend/cache/`, third-party clients
- **Responsibility**: Database connectivity, database clients, Upstash Redis caching adaptors, embedding model loading, document parses, and API integrations (Tavily, OpenAI).
- **Constraints**: Decoupled from application cores. Changes in infrastructure (e.g., swapping ChromaDB for Pinecone) must not break business logic.

---

## Data Flow Pattern (Request Life Cycle)

1. **Request Entry**: A user uploads a document through the Streamlit UI.
2. **API Controller**: Streamlit uploads the PDF via a POST endpoint to the FastAPI app (`backend/api/endpoints/documents.py`).
3. **Authentication Guard**: FastAPI dependency injection verifies the Supabase JWT (`backend/security/auth.py`).
4. **Use Case Execution**: The endpoint passes the file stream to the application service (`backend/services/ingestion_service.py`).
5. **Caching & Parsing**: The ingestion service calls the abstract cache interface to check if the file is processed. If not, it parses the PDF via LlamaIndex parser adapters (`backend/ingestion/`).
6. **Persistence**: The extracted chunks are embedded and sent to the abstract vector database repository (`backend/repositories/vector_repository.py`), which forwards them to ChromaDB.
7. **Response Out**: Success metrics are returned through the schema layers to the API controller, returning JSON to the Streamlit frontend.
