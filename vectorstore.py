import os
from langchain_postgres.vectorstores import PGVector
from embeddings.embedder import embeddings

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://rites_user:rites_pass@localhost:5432/rites_db")

# This is created to satisfy the prompt architecture request.
# However, since we use a custom 'vacancies' table schema, 
# our retriever will query the database directly using pgvector cosine_distance.
vectorstore = PGVector(
    embeddings=embeddings,
    collection_name="vacancies",
    connection=DATABASE_URL,
    use_jsonb=True,
)
