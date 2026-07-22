import os
import io
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from llama_index.core.schema import Document as LlamaDocument
from backend.database.models import Document
from backend.repositories.chroma_vector_store import ChromaVectorStore


@pytest.fixture
def auth_headers(generate_valid_jwt) -> dict:
    """Fixture providing valid Authorization headers for testing."""
    token = generate_valid_jwt(sub="usr-ingest-test", email="ingest@test.com")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def dummy_pdf() -> bytes:
    """Returns basic raw binary bytes simulating a PDF document structure."""
    return b"%PDF-1.5\n%Mock PDF details for test runs\n%%EOF"


def test_pdf_upload_pipeline_success(client: TestClient, auth_headers: dict, dummy_pdf: bytes, db_session):
    """
    Validates that a correctly formatted PDF upload successfully processes, parses,
    chunks, generates mock embeddings, writes to Chroma, and saves database metadata.
    """
    mock_pages = [
        LlamaDocument(text="Page one context. Database design standards.", metadata={"page_label": "1"}),
        LlamaDocument(text="Page two context. Cognitive agents configurations.", metadata={"page_label": "2"})
    ]

    # Patch IngestionService to return mock pages without executing physical LlamaIndex file reads
    with patch("backend.api.endpoints.documents.ingestion_service.parse_pdf", return_value=mock_pages) as mock_parse:
        file_payload = {"file": ("test_doc.pdf", io.BytesIO(dummy_pdf), "application/pdf")}
        response = client.post("/documents/upload", files=file_payload, headers=auth_headers)

        assert response.status_code == 201
        data = response.json()
        assert data["success"] is True
        assert data["filename"] == "test_doc.pdf"
        assert data["total_pages"] == 2
        assert data["chunk_count"] > 0
        assert data["status"] == "completed"

        # Verify metadata is successfully written to SQLite
        doc_id = data["document_id"]
        db_doc = db_session.query(Document).filter(Document.id == doc_id).first()
        assert db_doc is not None
        assert db_doc.original_filename == "test_doc.pdf"
        assert db_doc.status == "completed"

        # Verify local storage file exists
        stored_path = os.path.join("storage", "uploads", db_doc.stored_filename)
        assert os.path.exists(stored_path)

        # Cleanup local storage
        if os.path.exists(stored_path):
            os.remove(stored_path)


def test_pdf_upload_invalid_file_type(client: TestClient, auth_headers: dict):
    """
    Validates that non-PDF formats (e.g. text/markdown) are immediately rejected.
    """
    file_payload = {"file": ("unauthorized.txt", io.BytesIO(b"benign raw text string"), "text/plain")}
    response = client.post("/documents/upload", files=file_payload, headers=auth_headers)

    assert response.status_code == 400
    assert "invalid file format" in response.json()["error"]["message"].lower()


def test_pdf_upload_large_file_rejection(client: TestClient, auth_headers: dict):
    """
    Validates that files exceeding maximum upload limits are rejected.
    """
    oversized_data = b"x" * (101 * 1024 * 1024)  # 101MB payload
    file_payload = {"file": ("big_doc.pdf", io.BytesIO(oversized_data), "application/pdf")}
    response = client.post("/documents/upload", files=file_payload, headers=auth_headers)

    assert response.status_code == 413 or response.status_code == 400


def test_get_and_delete_document_api(client: TestClient, auth_headers: dict, dummy_pdf: bytes, db_session):
    """
    Tests metadata retrieval (GET /documents), single fetch (GET /documents/{id})
    and full cleanup pipeline (DELETE /documents/{id}).
    """
    mock_pages = [LlamaDocument(text="Dummy content for CRUD tests", metadata={"page_label": "1"})]

    with patch("backend.api.endpoints.documents.ingestion_service.parse_pdf", return_value=mock_pages):
        file_payload = {"file": ("crud_doc.pdf", io.BytesIO(dummy_pdf), "application/pdf")}
        upload_resp = client.post("/documents/upload", files=file_payload, headers=auth_headers)
        doc_id = upload_resp.json()["document_id"]

        # 1. Test GET /documents
        list_resp = client.get("/documents", headers=auth_headers)
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 1
        assert list_resp.json()[0]["document_id"] == doc_id

        # 2. Test GET /documents/{id}
        fetch_resp = client.get(f"/documents/{doc_id}", headers=auth_headers)
        assert fetch_resp.status_code == 200
        assert fetch_resp.json()["original_filename"] == "crud_doc.pdf"

        # 3. Test DELETE /documents/{id}
        del_resp = client.delete(f"/documents/{doc_id}", headers=auth_headers)
        assert del_resp.status_code == 200
        assert del_resp.json()["success"] is True

        # Confirm database deletion
        db_doc = db_session.query(Document).filter(Document.id == doc_id).first()
        assert db_doc is None

        # Confirm fetch now returns 404
        fetch_missing = client.get(f"/documents/{doc_id}", headers=auth_headers)
        assert fetch_missing.status_code == 404
