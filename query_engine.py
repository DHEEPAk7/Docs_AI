from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# --- CONFIGURATION ---
DB_CONNECTION_STRING = "postgresql://postgres:1234@localhost:5432/mydatabase"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
LLM_MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct" # A great small model
# For more power (requires more VRAM): "meta-llama/Meta-Llama-3-8B-Instruct"

class QueryEngine:
    def __init__(self):
        print("Initializing Query Engine...")
        # Check for GPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # Load embedding model
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=self.device)
        
        # Load the LLM and Tokenizer
        print(f"Loading LLM: {LLM_MODEL_NAME}...")
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        self.llm = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_NAME,
            device_map=self.device,
            torch_dtype="auto",
            trust_remote_code=True,
        )
        print("Query Engine Initialized.")

    def retrieve_context(self, query_text, top_k=5):
        """Finds the most relevant document chunks from the database."""
        conn = psycopg2.connect(DB_CONNECTION_STRING)
        register_vector(conn)
        cur = conn.cursor()

        # Create embedding for the query
        query_embedding = self.embedding_model.encode(query_text)

        # Perform vector similarity search
        # Using L2 distance here, but cosine similarity (<=>) or inner product (<#>) are also options
        cur.execute(
            "SELECT content, source_file FROM documents ORDER BY embedding <-> %s::vector LIMIT %s",
            (query_embedding, top_k)
        )
        results = cur.fetchall()
        
        cur.close()
        conn.close()
        return results

    def answer_query(self, query_text):
        """The main RAG pipeline function."""
        print(f"Received query: {query_text}")
        
        # 1. Retrieve relevant context
        context_results = self.retrieve_context(query_text)
        if not context_results:
            return "I could not find any relevant information in the provided documents to answer your question."

        context_str = "\n---\n".join([f"Source: {source}\nContent: {content}" for content, source in context_results])
        
        # 2. Construct the prompt for the LLM
        # This prompt engineering is critical for good results!
        prompt_template = f"""
        You are an expert assistant. Use the following context from internal documents to answer the user's question.
        If the context does not contain the answer, state that you don't have enough information from the documents.
        Do not use any external knowledge. Be concise and cite the source file(s) if possible.

        CONTEXT:
        {context_str}

        USER'S QUESTION:
        {query_text}

        ASSISTANT'S ANSWER:
        """
        
        # 3. Generate the answer with the LLM
        # For Phi-3, the chat template is specific
        messages = [
            {"role": "user", "content": prompt_template},
        ]
        
        inputs = self.tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to(self.device)

        # Generate response
        outputs = self.llm.generate(
            inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95
        )
        
        response_text = self.tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
        print(f"LLM Response: {response_text}")
        
        return response_text, context_results

# Example of how to use the engine
if __name__ == '__main__':
    engine = QueryEngine()
    
    # Make sure you have run ingest_data.py first!
    question = "What are the main conclusions from the project report?"
    answer = engine.answer_query(question)
    
    print("\n--- FINAL ANSWER ---")
    print(answer)


    