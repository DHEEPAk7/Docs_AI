# db_test.py
import psycopg2
import sys

# --- VERY IMPORTANT: USE YOUR REAL DATABASE CREDENTIALS HERE ---
# This MUST be the same string you use in your other python files.
DB_CONNECTION_STRING = "postgresql://postgres:1234@localhost:5432/mydatabase"

def run_test():
    conn = None
    try:
        # --- 1. Try to Connect ---
        print("Attempting to connect to the database...")
        conn = psycopg2.connect(DB_CONNECTION_STRING)
        cur = conn.cursor()
        print("✅ SUCCESS: Connection to the database established.")
        
        # --- 2. Try to Create the Extension ---
        print("\nAttempting to create the 'vector' extension...")
        # The 'IF NOT EXISTS' makes this safe to run multiple times.
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit() # Important to commit after creating an extension
        print("✅ SUCCESS: 'CREATE EXTENSION' command executed without error.")
        
        # --- 3. Try to Create a Table with a Vector Column ---
        print("\nAttempting to create a test table with a VECTOR column...")
        # We use a temporary table so it's cleaned up automatically after we disconnect
        cur.execute("""
            CREATE TEMPORARY TABLE test_vector_table (
                id serial primary key,
                embedding VECTOR(3)
            );
        """)
        conn.commit()
        print("✅ SUCCESS: Test table with VECTOR column created.")

        # --- 4. Try to insert a vector ---
        print("\nAttempting to insert a vector value...")
        cur.execute("INSERT INTO test_vector_table (embedding) VALUES (%s);", ([1.5, 2.5, 3.5],))
        conn.commit()
        print("✅ SUCCESS: Vector value inserted into the test table.")
        
        print("\n\n🎉 ALL DATABASE TESTS PASSED! Your database is configured correctly for pgvector.")

    except psycopg2.Error as e:
        # If any of the above steps fail, this will catch the error
        print(f"\n❌ DATABASE TEST FAILED.", file=sys.stderr)
        print(f"Error Type: {type(e).__name__}", file=sys.stderr)
        print(f"Error Details: {e}", file=sys.stderr)
        sys.exit(1) # Exit with an error code

    finally:
        # Make sure the connection is closed
        if conn:
            conn.close()
            print("\nConnection closed.")

if __name__ == "__main__":
    run_test()