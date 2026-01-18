import streamlit as st
import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
import sqlite3
import re
import torch
import os
import httpx
import time

# --- CONFIGURATION ---& "D:\Work Folder\Major Project\llm-test\venv-gpu\Scripts\Activate.ps1"

DB_PATH = "documents.db"
CHROMA_PATH = "vector_db"
COLLECTION_NAME = "my_documents"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
CROSS_ENCODER_MODEL_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
LLM_MODEL = 'llama3:8b'

# --- PAGE SETUP & CSS ---
st.set_page_config(
    page_title="Smart File Assistant",

    layout="wide"
)

st.markdown("""
<style>
@keyframes blink {
    0% { opacity: .2; }
    20% { opacity: 1; }
    100% { opacity: .2; }
}
.thinking-dot {
    display: inline-block;
    width: 0.4rem;
    height: 0.4rem;
    margin: 0 0.1rem;
    background: #888;
    border-radius: 50%;
    animation: blink 1.4s infinite both;
}
</style>
""", unsafe_allow_html=True)

st.title("Smart File Assistant")
st.markdown("Ask about your legal documents, or request a new one to be generated.")


# --- DATABASE FUNCTIONS FOR FEEDBACK ---
def init_feedback_db():
    """Initializes the feedback table in the database if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        query TEXT NOT NULL,
        response TEXT NOT NULL,
        rating INTEGER NOT NULL, -- 1 for up, -1 for down
        corrected_response TEXT,
        context TEXT
    )
    ''')
    conn.commit()
    conn.close()

def log_feedback(query, response, rating, corrected_response=None, context=None):
    """Logs the user's feedback into the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO feedback (query, response, rating, corrected_response, context) VALUES (?, ?, ?, ?, ?)",
        (query, response, rating, corrected_response, context)
    )
    conn.commit()
    conn.close()

# Initialize the feedback database at the start of the app
init_feedback_db()


# --- MODEL AND DATABASE LOADING (CACHED) ---
@st.cache_resource
def load_models_and_dbs():
    """Loads all necessary models and database connections."""
    print("Loading models...")
    # Determine which CUDA device to use. By default use the first CUDA device
    # but allow overriding with the environment variable PREFERRED_CUDA_DEVICE.
    preferred_idx = None
    try:
        preferred_idx = int(os.environ.get("PREFERRED_CUDA_DEVICE", ""))
    except Exception:
        preferred_idx = None

    if torch.cuda.is_available():
        if preferred_idx is not None and 0 <= preferred_idx < torch.cuda.device_count():
            device = f"cuda:{preferred_idx}"
        else:
            device = "cuda"
    else:
        device = "cpu"

    print(f"Using device: {device}")
    # If CUDA is available enable some performance flags
    if device == "cuda":
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
    else:
        # Inform the Streamlit UI that GPU isn't available and give install guidance
        try:
            st.warning(
                "GPU not detected — models will load on CPU.\n"
                "To enable GPU, install a CUDA-enabled PyTorch in your venv and ensure CUDA drivers are present.\n"
                "Example (select CUDA version appropriate for your system):\n"
                "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118\n"
                "See https://pytorch.org/get-started/locally/ for options."
            )
        except Exception:
            # If Streamlit isn't fully initialized yet, just print
            print("GPU not detected — running on CPU. See PyTorch installation instructions at https://pytorch.org/get-started/locally/")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
    cross_encoder_model = CrossEncoder(CROSS_ENCODER_MODEL_NAME, device=device)
    # Show selected device in the Streamlit UI (if running under Streamlit)
    try:
        if device.startswith("cuda"):
            # Resolve the real current CUDA device index for clarity
            try:
                cur_idx = torch.cuda.current_device()
                dev_name = torch.cuda.get_device_name(cur_idx)
                st.info(f"Using CUDA device {cur_idx}: {dev_name}")
            except Exception:
                st.info(f"Using CUDA device: {device}")
        else:
            st.info("Using CPU for model inference")
    except Exception:
        # Streamlit may not be fully initialized in some contexts; ignore UI update failures
        pass
    print("Connecting to databases...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    def sanitize_collection_name(name: str) -> str:
        """Return a Chroma-safe collection name: allowed chars [A-Za-z0-9._-],
        must start/end with alnum, length 3-512.
        """
        s = re.sub(r'[^A-Za-z0-9._-]', '_', name)
        s = re.sub(r'^[^A-Za-z0-9]+', '', s)
        s = re.sub(r'[^A-Za-z0-9]+$', '', s)
        if not s:
            s = 'collection'
        if len(s) < 3:
            s = (s + 'coll')[:3]
        if len(s) > 512:
            s = s[:512]
        return s

    collection_name_used = sanitize_collection_name(COLLECTION_NAME)
    if collection_name_used != COLLECTION_NAME:
        print(f"Sanitized collection name '{COLLECTION_NAME}' -> '{collection_name_used}'")

    try:
        collection = chroma_client.get_collection(name=collection_name_used)
    except Exception:
        # If the collection does not exist, create it so the app can continue.
        try:
            print(f"Chroma collection '{collection_name_used}' not found; creating it.")
            collection = chroma_client.create_collection(name=collection_name_used)
            print(f"Created Chroma collection: {collection_name_used}")
        except Exception as create_err:
            print(f"Failed to create Chroma collection: {create_err}")
            raise
    print("Models and databases loaded successfully.")
    return embedding_model, cross_encoder_model, collection

embedding_model, cross_encoder_model, collection = load_models_and_dbs()


# --- CORE LOGIC: Q&A and GENERATION FUNCTIONS ---

def get_rag_qa_stream(query_text: str, n_initial_retrieve: int = 15, n_final: int = 5):
    """
    Performs RAG with Re-ranking, yielding status updates and the final response.
    """
    # Stage 1: Analyzing query
    yield {'type': 'status', 'content': 'Analyzing your question...'}
    query_embedding = embedding_model.encode(query_text, convert_to_tensor=False).tolist()
    time.sleep(0.5)

    # Stage 2: Retrieving documents
    yield {'type': 'status', 'content': 'Searching for relevant documents...'}
    results = collection.query(query_embeddings=[query_embedding], n_results=n_initial_retrieve)
    retrieved_docs = results['documents'][0]
    time.sleep(0.5)

    if not retrieved_docs:
        yield {'type': 'response', 'content': "I could not find any potentially relevant information."}
        yield {'type': 'context', 'content': 'No context found.'}
        return

    # Stage 3: Re-ranking for accuracy
    yield {'type': 'status', 'content': 'Verifying sources and re-ranking results...'}
    pairs = [[query_text, doc] for doc in retrieved_docs]
    scores = cross_encoder_model.predict(pairs)
    scored_docs = sorted(zip(scores, retrieved_docs), reverse=True)
    top_k_docs = [doc for score, doc in scored_docs[:n_final]]
    time.sleep(0.5)
    
    # Stage 4: Compiling context
    yield {'type': 'status', 'content': 'Compiling final context...'}
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    context_chunks_with_source = []
    for doc_content in top_k_docs:
        cursor.execute("SELECT source FROM chunks WHERE content = ?", (doc_content,))
        source_result = cursor.fetchone()
        source = source_result[0] if source_result else "Unknown Source"
        context_chunks_with_source.append({'content': doc_content, 'source': source})
    conn.close()
    
    final_context_str = "\n\n---\n\n".join([f"Source: {chunk['source']}\nContent: {chunk['content']}" for chunk in context_chunks_with_source])
    prompt_template = f"""
    You are a meticulous and factual AI legal assistant. Your task is to answer the user's question based *only* on the provided context.
    Analyze the context carefully. If the exact answer is not present, state that clearly. Do not infer or add information not present in the text.
    Cite the source of the information for every claim you make.

    CONTEXT:
    {final_context_str}

    QUESTION:
    {query_text}

    ANSWER:
    """

    # Stage 5: Generating the final answer
    yield {'type': 'status', 'content': 'Generating the final answer...'}
    # Resolve Ollama model name: prefer configured `LLM_MODEL`, fall back to first available model
    selected_model = LLM_MODEL
    try:
        resp = httpx.get("http://localhost:11434/v1/models", timeout=3.0)
        resp.raise_for_status()
        json_payload = resp.json()
        models = json_payload.get('data', json_payload) if isinstance(json_payload, dict) else json_payload
        # models should be an iterable of model dicts
        available_ids = []
        for m in models:
            if not isinstance(m, dict):
                continue
            mid = m.get('id') or m.get('object') or ''
            if mid:
                available_ids.append(mid)
        # prefer exact match
        if LLM_MODEL in available_ids:
            selected_model = LLM_MODEL
        else:
            # try prefix match like 'llama3' -> 'llama3:8b'
            for mid in available_ids:
                if mid.startswith(f"{LLM_MODEL}:") or mid.startswith(LLM_MODEL):
                    selected_model = mid
                    break
            else:
                # fallback to first available
                if available_ids:
                    selected_model = available_ids[0]
        if selected_model != LLM_MODEL:
            yield {'type': 'status', 'content': f"Using Ollama model: {selected_model} (configured: {LLM_MODEL})"}
    except Exception:
        # If we cannot reach Ollama HTTP API here, keep configured model and let ollama.chat raise/connect error
        selected_model = LLM_MODEL

    try:
        stream = ollama.chat(model=selected_model, messages=[{'role': 'user', 'content': prompt_template}], stream=True)
    except httpx.ConnectError:
        yield {
            'type': 'response',
            'content': (
                "Error: cannot connect to the Ollama server (http://localhost:11434). "
                "Make sure the Ollama daemon is installed and running. "
                "See https://ollama.ai for installation and start instructions."
            )
        }
        return
    except Exception as e:
        yield {'type': 'response', 'content': f"Ollama error: {e}"}
        return

    for chunk in stream:
        yield {'type': 'response', 'content': chunk['message']['content']}
    
    yield {'type': 'context', 'content': final_context_str}

def generate_document_from_template_stream(user_prompt: str, template_type: str):
    """Finds a template and uses the LLM to fill it out, yielding status updates."""
    # ... (This function can be built out similarly to the Q&A one, yielding status updates) ...
    yield {'type': 'status', 'content': f"Searching for '{template_type}' template..."}
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT content FROM chunks WHERE template_type = ? AND is_template = 1 LIMIT 1", (template_type,))
    result = cursor.fetchone()
    conn.close()
    time.sleep(0.5)

    if not result:
        yield {'type': 'response', 'content': f"I'm sorry, I could not find a template for '{template_type}'."}
        yield {'type': 'context', 'content': 'No template found.'}
        return

    template_content = result[0]
    final_context_str = f"Template Used: {template_type}\n\n{template_content}"

    yield {'type': 'status', 'content': 'Preparing the document...'}
    prompt_template = f"""
    You are an expert document writer. Your task is to complete the following document template using the user's details.
    Follow the structure exactly. Only replace placeholder text with the user's information.

    DOCUMENT TEMPLATE:\n---\n{template_content}\n---
    USER'S DETAILS AND REQUEST:\n---\n{user_prompt}\n---
    COMPLETED DOCUMENT:
    """

    yield {'type': 'status', 'content': 'Generating the new document...'}
    # Resolve model similarly as above
    selected_model = LLM_MODEL
    try:
        resp = httpx.get("http://localhost:11434/v1/models", timeout=3.0)
        resp.raise_for_status()
        json_payload = resp.json()
        models = json_payload.get('data', json_payload) if isinstance(json_payload, dict) else json_payload
        available_ids = []
        for m in models:
            if not isinstance(m, dict):
                continue
            mid = m.get('id') or m.get('object') or ''
            if mid:
                available_ids.append(mid)
        if LLM_MODEL in available_ids:
            selected_model = LLM_MODEL
        else:
            for mid in available_ids:
                if mid.startswith(f"{LLM_MODEL}:") or mid.startswith(LLM_MODEL):
                    selected_model = mid
                    break
            else:
                if available_ids:
                    selected_model = available_ids[0]
        if selected_model != LLM_MODEL:
            yield {'type': 'status', 'content': f"Using Ollama model: {selected_model} (configured: {LLM_MODEL})"}
    except Exception:
        selected_model = LLM_MODEL

    try:
        stream = ollama.chat(model=selected_model, messages=[{'role': 'user', 'content': prompt_template}], stream=True)
    except httpx.ConnectError:
        yield {
            'type': 'response',
            'content': (
                "Error: cannot connect to the Ollama server (http://localhost:11434). "
                "Make sure the Ollama daemon is installed and running. "
                "See https://ollama.ai for installation and start instructions."
            )
        }
        return
    except Exception as e:
        yield {'type': 'response', 'content': f"Ollama error: {e}"}
        return

    for chunk in stream:
        yield {'type': 'response', 'content': chunk['message']['content']}
    
    yield {'type': 'context', 'content': final_context_str}


# --- MAIN CHAT INTERFACE LOGIC ---

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display prior messages
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Display feedback buttons only for the last assistant message
        if message["role"] == "assistant" and i == len(st.session_state.messages) - 1:
            feedback_key_suffix = i
            col1, col2, rest = st.columns([1, 1, 10])
            col1.button("👍", key=f"up_{feedback_key_suffix}", on_click=log_feedback, args=(st.session_state.messages[i-1]['content'], message['content'], 1, None, message.get('context')))
            col2.button("👎", key=f"down_{feedback_key_suffix}", on_click=log_feedback, args=(st.session_state.messages[i-1]['content'], message['content'], -1, None, message.get('context')))


if prompt := st.chat_input("Ask a question or request a document..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        thinking_container = st.container()
        with thinking_container:
            with st.expander("✨ **Thinking...**", expanded=True):
                status_placeholder = st.empty()
        
        response_container = st.empty()
        full_response_content = ""
        final_context = ""

        # Intent Detection
        generation_keywords = {"leave letter": "leave_letter", "petition": "petition"}
        matched_template_type = None
        for keyword, template_name in generation_keywords.items():
            if keyword in prompt.lower():
                matched_template_type = template_name
                break

        if matched_template_type:
            response_generator = generate_document_from_template_stream(prompt, matched_template_type)
        else:
            response_generator = get_rag_qa_stream(prompt)

        for chunk in response_generator:
            if chunk['type'] == 'status':
                status_placeholder.markdown(f"{chunk['content']}<span class='thinking-dot'></span><span class='thinking-dot'></span><span class='thinking-dot'></span>", unsafe_allow_html=True)
            elif chunk['type'] == 'response':
                full_response_content += chunk['content']
                response_container.markdown(full_response_content + " ▌")
            elif chunk['type'] == 'context':
                final_context = chunk['content']
    
    thinking_container.empty()
    response_container.markdown(full_response_content)

    # Add the final, complete response and its context to the chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response_content,
        "context": final_context # Store context with the message
    })
    
    # Rerun to display the feedback buttons on the newly added message
    st.rerun()