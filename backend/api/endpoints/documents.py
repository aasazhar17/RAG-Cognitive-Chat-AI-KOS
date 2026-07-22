import os
import uuid
import logging
from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File
from sqlalchemy.orm import Session

from backend.database.session import get_db
from backend.database.models import Document
from backend.schemas.auth import AuthenticatedUser
from backend.security.auth import get_current_user
from backend.api.dependencies import get_vector_store
from backend.api.endpoints.core import answer_cache
from backend.repositories.base_vector_store import BaseVectorStore

from backend.services.ingestion_service import IngestionService
from backend.services.chunking_service import ChunkingService
from backend.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

UPLOAD_DIR = os.path.join("storage", "uploads")
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB limit

# Ensure upload directory exists
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Instantiate stateless parsing/chunking/embedding services
ingestion_service = IngestionService()
chunking_service = ChunkingService()
embedding_service = EmbeddingService()


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    vector_store: BaseVectorStore = Depends(get_vector_store),
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    POST /documents/upload
    Endpoint enforcing PDF type checks, size limits (10MB), and executing
    the full parsing, chunking, embedding, and ChromaDB vector write pipeline.
    """
    # 1. Type validation: reject non-PDF
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only PDF documents are allowed."
        )

    # 2. File size verification (Max 10MB)
    try:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)
    except Exception as e:
        logger.error(f"Error checking file size: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read file size metadata."
        )

    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds size limit of {MAX_FILE_SIZE // (1024 * 1024)}MB."
        )

    # 3. Detect if this user has already uploaded a document with the same filename.
    existing_doc = db.query(Document).filter(
        Document.original_filename == file.filename,
        Document.uploaded_by == current_user.id
    ).first()

    if existing_doc:
        logger.info(
            f"Replacing existing document upload {existing_doc.id} "
            f"for user {current_user.id} with new file {file.filename}"
        )

    # 4. Create unique storage filename for the new upload
    unique_id = str(uuid.uuid4())
    stored_filename = f"{unique_id}.pdf"
    file_path = os.path.join(UPLOAD_DIR, stored_filename)

    # 5. Insert initial processing metadata into PostgreSQL/SQLite
    db_doc = Document(
        id=unique_id,
        original_filename=file.filename,
        stored_filename=stored_filename,
        uploaded_by=current_user.id,
        status="processing",
        total_pages=0,
        chunk_count=0
    )
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)

    # 5. Write PDF content to disk
    try:
        with open(file_path, "wb") as buffer:
            # Read content in chunks to be memory efficient
            while True:
                content = await file.read(1024 * 1024)
                if not content:
                    break
                buffer.write(content)
    except Exception as e:
        logger.error(f"Failed to write file to local storage directory: {e}", exc_info=True)
        db_doc.status = "failed"
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Storage write failure during document save."
        )

    # 6. Execute PDF Ingestion, Chunking, and Embedding
    try:
        # Load PDF using SimpleDirectoryReader
        pages = ingestion_service.parse_pdf(file_path)
        
        # Partition pages using SentenceSplitter
        nodes = chunking_service.split_documents(pages)

        # Map nodes to texts, page numbers, and embeddings
        chunks = [node.text for node in nodes]
        if not chunks:
            raise ValueError("No quality chunks were produced from the uploaded PDF")
        
        # Helper to convert page metadata string safely to integer
        def extract_page_num(node) -> int:
            page_val = node.metadata.get("page_label", "1")
            try:
                return int(page_val)
            except ValueError:
                return 1

        page_numbers = [extract_page_num(node) for node in nodes]
        embeddings = embedding_service.get_embeddings(chunks)

        # Write embeddings and metadata to ChromaDB Vector Store
        vector_store.add_documents(
            document_id=db_doc.id,
            filename=file.filename,
            chunks=chunks,
            page_numbers=page_numbers,
            embeddings=embeddings
        )

        # 7. Update database metadata status to completed
        db_doc.status = "completed"
        db_doc.total_pages = len(pages)
        db_doc.chunk_count = len(nodes)
        db.commit()
        db.refresh(db_doc)

        # 8. If this upload replaces an existing document, purge the previous vectors,
        #    local file copy, and metadata record after successful ingestion.
        replacement_performed = False
        if existing_doc:
            try:
                vector_store.delete_document(existing_doc.id)
            except Exception as e:
                logger.error(f"Failed to delete old vectors for replacement document {existing_doc.id}: {e}")

            old_file_path = os.path.join(UPLOAD_DIR, existing_doc.stored_filename)
            if os.path.exists(old_file_path):
                try:
                    os.remove(old_file_path)
                    logger.info(f"Deleted replaced file from storage: {old_file_path}")
                except Exception as e:
                    logger.error(f"Failed to delete replaced storage file {old_file_path}: {e}")

            try:
                db.delete(existing_doc)
                db.commit()
                replacement_performed = True
                logger.info(f"Replaced existing document record {existing_doc.id}.")
            except Exception as e:
                logger.error(f"Failed to remove old document metadata {existing_doc.id}: {e}")

        # 9. Invalidate cached answers so old query responses do not persist after new uploads
        answer_cache.clear()

        logger.info(f"Ingestion pipeline completed for document {db_doc.id}")
        response = {
            "success": True,
            "document_id": str(db_doc.id),
            "filename": db_doc.original_filename,
            "total_pages": db_doc.total_pages,
            "chunk_count": db_doc.chunk_count,
            "status": db_doc.status
        }
        if replacement_performed:
            response["replaced_existing_document"] = True
            response["replaced_document_id"] = existing_doc.id
        return response

    except Exception as e:
        logger.error(f"Parsing pipeline failed for document {db_doc.id}. Error: {e}", exc_info=True)
        db_doc.status = "failed"
        db.commit()
        
        # Clean up local file if processing failed
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as clean_err:
                logger.error(f"Failed to remove bad upload file: {clean_err}")
                
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Parsing error occurred during document ingestion: {str(e)}"
        )


@router.get("", status_code=status.HTTP_200_OK)
async def list_documents(
    db: Session = Depends(get_db),
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> List[Dict[str, Any]]:
    """
    GET /documents
    Retrieves all document metadata records uploaded by the current authenticated user.
    """
    docs = db.query(Document).filter(Document.uploaded_by == current_user.id).all()
    return [
        {
            "document_id": d.id,
            "original_filename": d.original_filename,
            "uploaded_at": d.uploaded_at,
            "status": d.status,
            "total_pages": d.total_pages,
            "chunk_count": d.chunk_count
        }
        for d in docs
    ]


@router.get("/{document_id}", status_code=status.HTTP_200_OK)
async def get_document(
    document_id: str,
    db: Session = Depends(get_db),
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    GET /documents/{id}
    Retrieves metadata details for a specific document ID.
    Raises HTTP 404 if document doesn't exist or is not owned by the user.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.uploaded_by == current_user.id
    ).first()

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found."
        )

    return {
        "document_id": doc.id,
        "original_filename": doc.original_filename,
        "stored_filename": doc.stored_filename,
        "uploaded_at": doc.uploaded_at,
        "status": doc.status,
        "total_pages": doc.total_pages,
        "chunk_count": doc.chunk_count
    }


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    vector_store: BaseVectorStore = Depends(get_vector_store),
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    DELETE /documents/{id}
    Removes document file from local storage, purges chunks from ChromaDB,
    and removes metadata from relational tables.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.uploaded_by == current_user.id
    ).first()

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or access denied."
        )

    # 1. Delete local PDF file from storage/uploads/
    file_path = os.path.join(UPLOAD_DIR, doc.stored_filename)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            logger.info(f"Deleted local file: {file_path}")
        except Exception as e:
            logger.error(f"Failed to delete local document file {file_path}: {e}")

    # 2. Delete vectors from ChromaDB
    try:
        vector_store.delete_document(doc.id)
    except Exception as e:
        logger.error(f"Error purging vectors for document {doc.id} from Chroma: {e}")

    # 3. Delete metadata record from SQL
    db.delete(doc)
    db.commit()

    # 4. Invalidate cached answers after document deletion
    answer_cache.clear()

    logger.info(f"Successfully deleted document {document_id}")
    return {
        "success": True,
        "message": f"Successfully deleted document {doc.original_filename}."
    }
