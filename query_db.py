import psycopg
import os
from dotenv import load_dotenv

load_dotenv()

conn_info = f"host={os.getenv('DBHOST')} dbname={os.getenv('DBNAME')} user={os.getenv('DBUSER')} password={os.getenv('DBPASS')}"

try:
    with psycopg.connect(conn_info) as conn:
        with conn.cursor() as cur:
            # Check if table exists
            cur.execute("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_schema = 'dynamic_prompt' AND table_name = 'custom_categories')")
            exists = cur.fetchone()[0]
            if not exists:
                print("Table dynamic_prompt.custom_categories does not exist.")
            else:
                # Total row count
                cur.execute("SELECT count(*) FROM dynamic_prompt.custom_categories")
                total_count = cur.fetchone()[0]
                
                if total_count == 0:
                    print("Table is empty.")
                else:
                    # Matches pattern
                    cur.execute("SELECT count(*) FROM dynamic_prompt.custom_categories WHERE token ~ '^_custom/.+_$'")
                    matches_count = cur.fetchone()[0]
                    
                    # Does not match pattern
                    cur.execute("SELECT count(*) FROM dynamic_prompt.custom_categories WHERE token !~ '^_custom/.+_$'")
                    non_matches_count = cur.fetchone()[0]
                    
                    # Cardinality > 0
                    cur.execute("SELECT count(*) FROM dynamic_prompt.custom_categories WHERE cardinality(token_aliases) > 0")
                    cardinality_count = cur.fetchone()[0]
                    
                    # Sample rows
                    cur.execute("SELECT id, title, token, token_aliases FROM dynamic_prompt.custom_categories LIMIT 10")
                    samples = cur.fetchall()
                    
                    print(f"Total row count: {total_count}")
                    print(f"Matches count: {matches_count}")
                    print(f"Non-matches count: {non_matches_count}")
                    print(f"Cardinality > 0 count: {cardinality_count}")
                    print("\nSample Rows:")
                    for row in samples:
                        print(f"ID: {row[0]}, Title: {row[1]}, Token: {row[2]}, Aliases: {row[3]}")

except Exception as e:
    print(f"Error: {e}")
