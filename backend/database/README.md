# Database Module

## Purpose
This module handles connections to persistent databases (Supabase/PostgreSQL) and vector databases (ChromaDB).

## Design
- Houses clients, connection pool setups, and database initialization logic.
- Follows the Clean Architecture infrastructure boundary; repositories will use this module to perform actual DB CRUD or vector search operations.
