# Schemas Module

## Purpose
This module defines request, response, and transfer Pydantic schemas.

## Design
- Validates data at system boundaries (e.g., HTTP payloads, API query responses).
- Decoupled from internal database entities.
