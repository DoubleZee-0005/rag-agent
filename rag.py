import os
from groq import Groq
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from sqlalchemy import text
from models import Document
from dotenv import load_dotenv

load_dotenv()

# Initialize models
# all-MiniLM-L6-v2 is fast and efficient (384 dimensions)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def get_embedding(text: str):
    return embedding_model.encode(text).tolist()

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    """Splits text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

def process_pdf(pdf_file):
    """Extracts text from a PDF file and returns chunks."""
    from pypdf import PdfReader
    reader = PdfReader(pdf_file)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"
    
    return chunk_text(full_text)

def add_document(db: Session, content: str, metadata_info: str = None):
    # This now handles multiple chunks if needed
    chunks = chunk_text(content)
    added_docs = []
    for chunk in chunks:
        embedding = get_embedding(chunk)
        db_doc = Document(content=chunk, metadata_info=metadata_info, embedding=embedding)
        db.add(db_doc)
        added_docs.append(db_doc)
    
    db.commit()
    return added_docs

def search_documents(db: Session, query: str, limit: int = 5):
    query_embedding = get_embedding(query)
    
    # Use pgvector's L2 distance (<->) or cosine distance (<=>)
    # Cosine distance: 1 - cosine_similarity
    results = db.query(Document).order_by(
        Document.embedding.cosine_distance(query_embedding)
    ).limit(limit).all()
    
    return results

def get_rag_response(db: Session, user_query: str):
    # 1. Retrieve context
    context_docs = search_documents(db, user_query)
    context_text = "\n".join([doc.content for doc in context_docs])
    
    # 2. Build prompt
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user's question.
    If the context doesn't contain the answer, say "I don't know based on the provided context."
    
    Context:
    {context_text}
    
    Question:
    {user_query}
    
    Answer:
    """
    
    # 3. Call Groq
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=1024,
    )
    
    return {
        "answer": completion.choices[0].message.content,
        "context": [doc.content for doc in context_docs]
    }
