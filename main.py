from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
from contextlib import asynccontextmanager
from pydantic import BaseModel
import io

from database import get_db, check_connection, engine, Base
import models
import rag

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: verify DB connection & create tables
    check_connection()
    Base.metadata.create_all(bind=engine)
    print("📦 Tables created / verified.")
    yield


app = FastAPI(lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str

class DocumentRequest(BaseModel):
    content: str
    metadata_info: str = None

@app.get("/")
async def read_root():
    return {"message": "RAG API is running"}

@app.post("/upload-doc")
async def upload_document(req: DocumentRequest, db: Session = Depends(get_db)):
    docs = rag.add_document(db, req.content, req.metadata_info)
    return {"message": f"Document uploaded and split into {len(docs)} chunks", "chunk_ids": [d.id for d in docs]}

@app.post("/upload-file")
async def upload_file(file: UploadFile = File(...), db: Session = Depends(get_db)):
    filename = file.filename.lower()
    
    if filename.endswith(".pdf"):
        content = await file.read()
        pdf_file = io.BytesIO(content)
        chunks = rag.process_pdf(pdf_file)
    elif filename.endswith(".txt"):
        content = await file.read()
        text_content = content.decode("utf-8")
        chunks = rag.chunk_text(text_content)
    else:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported")
    
    added_docs = []
    for chunk in chunks:
        embedding = rag.get_embedding(chunk)
        db_doc = models.Document(content=chunk, metadata_info=file.filename, embedding=embedding)
        db.add(db_doc)
        added_docs.append(db_doc)
    
    db.commit()
    return {"message": f"File processed and split into {len(added_docs)} chunks", "filename": file.filename}

@app.post("/query")
async def query_rag(req: QueryRequest, db: Session = Depends(get_db)):
    try:
        response = rag.get_rag_response(db, req.query)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/db-check")
async def db_check(db: Session = Depends(get_db)):
    """Quick endpoint to verify the DB session is working."""
    from sqlalchemy import text
    result = db.execute(text("SELECT version()")).fetchone()
    return {"postgres_version": result[0]}