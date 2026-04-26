from sqlalchemy import Column, Integer, String, Text, DateTime
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    metadata_info = Column(String, nullable=True) # Renamed to avoid reserved word conflicts if any
    embedding = Column(Vector(384)) # 384 is the dimension for many sentence-transformers models (e.g. all-MiniLM-L6-v2)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
