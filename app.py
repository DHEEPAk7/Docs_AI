# app.py
import sqlite3
import chromadb
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import ollama # The Ollama python client

# --- CONFIGURATION ---
DB_PATH = "documents.db"
CHROMA_PATH = "vector_db"
COLLECTION_NAME = "my_documents"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
LLM_MODEL = 'llama3' # The model you pulled with ollama

# --- INITIALIZATION ---
app = FastAPI()

# A simple frontend using Jinja2Templates
templates = Jinja2Templates(directory="templates")

print("Loading models...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_collection(name=COLLECTION_NAME)
print("Models loaded.")

# --- RAG CORE LOGIC ---
def query_rag(query_text: str, n_results: int = 5) -> str:
    """
    Performs the Retrieval-Augmented Generation.
    """
    print(f"Received query: {query_text}")

    # 1. Embed the query
    query_embedding = embedding_model.encode(query_text, convert_to_tensor=False).tolist()

    # 2. Search ChromaDB for relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    
    retrieved_chunk_ids = results['ids'][0]
    # 'documents' contains the text, but we'll fetch from SQLite for consistency
    # retrieved_documents = results['documents'][0] 
    
    # 3. Retrieve full chunk text from SQLite using the IDs
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row # Makes rows behave like dictionaries
    cursor = conn.cursor()
    
    # Create a placeholder string for the IN clause
    placeholders = ','.join('?' for _ in retrieved_chunk_ids)
    query = f"SELECT content, source FROM chunks WHERE id IN ({placeholders})"
    
    cursor.execute(query, retrieved_chunk_ids)
    context_chunks = cursor.fetchall()
    conn.close()
    
    if not context_chunks:
        return "I could not find any relevant information in the provided documents."

    # 4. Construct the prompt
    context_str = "\n\n---\n\n".join([f"Source: {chunk['source']}\nContent: {chunk['content']}" for chunk in context_chunks])
    
    prompt_template = f"""
    You are a helpful AI assistant. Your task is to answer the user's question based *only* on the provided context.
    If the information is not in the context, say that you cannot find the answer in the documents.
    Do not use any external knowledge.

    CONTEXT:
    {context_str}

    QUESTION:
    {query_text}

    ANSWER:
    """
    print("--- CONSTRUCTED PROMPT ---")
    print(prompt_template)
    print("--------------------------")


    # 5. Call the LLM with the prompt
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {'role': 'system', 'content': 'You are a helpful assistant that answers questions based only on the provided context.'},
                {'role': 'user', 'content': prompt_template}
            ]
        )
        return response['message']['content']
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return "There was an error communicating with the language model."

# --- API ENDPOINTS ---
@app.get("/", response_class=HTMLResponse)
async def get_home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/query", response_class=HTMLResponse)
async def post_query(request: Request, query: str = Form(...)):
    answer = query_rag(query)
    return templates.TemplateResponse("index.html", {"request": request, "answer": answer, "query": query})