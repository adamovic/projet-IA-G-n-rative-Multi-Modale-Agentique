-- ==============================================================================
-- MaintiDoc Database Schema - PostgreSQL with PGVector
-- Vector tables (data_maintidoc_text 768-d, data_maintidoc_clip 512-d) are created
-- by LlamaIndex PGVectorStore, see ingestion/indexer.py
-- ==============================================================================

-- 1. Enable the vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Documents table (Master tracking with SHA-256 deduplication)
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename VARCHAR(255) NOT NULL,
    file_hash VARCHAR(64) UNIQUE NOT NULL,
    file_path TEXT NOT NULL,
    total_pages INT NOT NULL DEFAULT 1,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    doc_metadata JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_documents_file_hash ON documents(file_hash);
