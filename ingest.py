# ingest.py (Updated for Multi-Format Support)
import os
import sqlite3
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import re
import docx  # For .docx files
import pandas as pd  # For .csv and .xlsx files
from pptx import Presentation  # For .pptx files

# --- CONFIGURATION (Unchanged) ---
DATA_DIR = "knowledge base"
DB_PATH = "documents.db"
CHROMA_PATH = "vector_db"
COLLECTION_NAME = "my_documents"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'

# --- 1. INITIALIZE (Unchanged, so not shown for brevity) ---
print("Initializing models and databases...")
# ... (same initialization code as before) ...
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    template_type TEXT,
    is_template BOOLEAN DEFAULT 0
)
''')
conn.commit()
print("Initialization complete.")


# --- 2. EXPANDED DATA EXTRACTION FUNCTIONS ---

def extract_text_from_txt(file_path):
    print(f"Extracting text from TXT: {file_path}")
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def extract_text_from_pdf(file_path):
    print(f"Extracting text from PDF: {file_path}")
    doc = fitz.open(file_path)
    text_content = ""
    for page_num, page in enumerate(doc):
        text_content += f"Page {page_num + 1}:\n{page.get_text()}\n\n"
    return text_content

def extract_text_from_image(file_path):
    print(f"Extracting text (OCR) from Image: {file_path}")
    try:
        return pytesseract.image_to_string(Image.open(file_path))
    except Exception as e:
        print(f"Could not process image {file_path}: {e}")
        return ""

def extract_text_from_docx(file_path):
    print(f"Extracting text from DOCX: {file_path}")
    try:
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e:
        print(f"Could not process DOCX {file_path}: {e}")
        return ""

def extract_text_from_csv(file_path):
    print(f"Extracting text from CSV: {file_path}")
    try:
        # We convert the CSV to a string representation for the LLM to understand.
        df = pd.read_csv(file_path)
        return df.to_string()
    except Exception as e:
        print(f"Could not process CSV {file_path}: {e}")
        return ""
        
def extract_text_from_excel(file_path):
    print(f"Extracting text from Excel: {file_path}")
    try:
        # Read all sheets and concatenate them
        xls = pd.ExcelFile(file_path)
        full_text = ""
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            # Add sheet name as a header
            full_text += f"--- Sheet: {sheet_name} ---\n"
            full_text += df.to_string() + "\n\n"
        return full_text
    except Exception as e:
        print(f"Could not process Excel file {file_path}: {e}")
        return ""

def extract_text_from_pptx(file_path):
    print(f"Extracting text from PowerPoint: {file_path}")
    try:
        prs = Presentation(file_path)
        full_text = ""
        for i, slide in enumerate(prs.slides):
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slide_text.append(shape.text)
            if slide_text:
                full_text += f"--- Slide {i+1} ---\n" + "\n".join(slide_text) + "\n\n"
        return full_text
    except Exception as e:
        print(f"Could not process PowerPoint file {file_path}: {e}")
        return ""

# --- 3. PROCESSING AND INGESTION LOGIC (Updated to use new extractors) ---

def process_and_store_document(file_path, source_name):
    template_type = None
    is_template = False
    match = re.match(r"template_([a-zA-Z0-9_]+)\.", source_name, re.IGNORECASE)
    if match:
        template_type = match.group(1).lower()
        is_template = True
        print(f"'{source_name}' identified as a template of type: {template_type}")

    # Central dispatch for extraction based on file extension
    content = ""
    ext = os.path.splitext(source_name)[1].lower()
    
    if ext == ".pdf":
        content = extract_text_from_pdf(file_path)
    elif ext == ".txt":
        content = extract_text_from_txt(file_path)
    elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
        content = extract_text_from_image(file_path)
    elif ext == ".docx":
        content = extract_text_from_docx(file_path)
    elif ext == ".csv":
        content = extract_text_from_csv(file_path)
    elif ext in [".xls", ".xlsx"]:
        content = extract_text_from_excel(file_path)
    elif ext == ".pptx":
        content = extract_text_from_pptx(file_path)
    elif ext == ".md":
        content = extract_text_from_txt(file_path)
    elif ext == ".doc":
        content = extract_text_from_docx(file_path)  # Using docx for .doc files
    else:
        print(f"Skipping unsupported file type: {ext}")
        return

    if not content or not content.strip():
        print(f"No content extracted from {source_name}. Skipping.")
        return

    # Store based on whether it's a template or normal doc (Unchanged)
    # ... (same logic as before) ...
    if is_template:
        print(f"Storing '{source_name}' as a single template chunk.")
        cursor.execute(
            "INSERT INTO chunks (content, source, template_type, is_template) VALUES (?, ?, ?, ?)",
            (content, source_name, template_type, 1)
        )
        conn.commit()
    else:
        chunks = text_splitter.split_text(content)
        print(f"Split '{source_name}' into {len(chunks)} chunks for Q&A.")
        for i, chunk_text in enumerate(chunks):
            cursor.execute(
                "INSERT INTO chunks (content, source, is_template) VALUES (?, ?, ?)",
                (chunk_text, source_name, 0)
            )
            conn.commit()
            chunk_id = cursor.lastrowid
            embedding = embedding_model.encode(chunk_text, convert_to_tensor=False).tolist()
            collection.add(
                embeddings=[embedding],
                documents=[chunk_text],
                metadatas=[{"source": source_name}],
                ids=[str(chunk_id)]
            )

# --- 4. MAIN EXECUTION (Unchanged) ---
if __name__ == "__main__":
    print("Starting ingestion process...")
    # It's good practice to reset for development
    print("Clearing existing data...")
    cursor.execute("DROP TABLE IF EXISTS chunks")
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception as e:
        print("Chroma collection didn't exist, which is fine.")
    conn.commit()
    # Recreate tables and collection
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT NOT NULL,
        source TEXT NOT NULL,
        template_type TEXT,
        is_template BOOLEAN DEFAULT 0
    )
    ''')
    conn.commit()
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    for filename in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, filename)
        if os.path.isfile(file_path):
            process_and_store_document(file_path, filename)

    conn.close()
    print("---------------------------------")
    print("Ingestion complete!")
    print(f"Total Q&A chunks in vector store: {collection.count()}")
    print("---------------------------------")