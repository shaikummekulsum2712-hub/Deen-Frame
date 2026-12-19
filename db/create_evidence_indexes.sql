-- WHAT: Builds fast search indexes for the Quran and Hadith vectors.
-- WHY:  Without an index, every search compares the question against all ~21,000 rows.
--       An HNSW index finds the closest ones quickly. Search works without it, just slower.
-- HOW:  Run once in the Supabase SQL editor AFTER the loaders have filled the tables.
--       vector_cosine_ops matches the <=> (cosine distance) search used in the code.

CREATE INDEX IF NOT EXISTS quran_ayahs_embedding_idx
    ON quran_ayahs USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS hadiths_embedding_idx
    ON hadiths USING hnsw (embedding vector_cosine_ops);
