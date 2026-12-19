-- WHAT: One-time database setup that turns on the pgvector extension.
-- WHY:  Phase 5 stores Quran and Hadith text as vectors so we can search them by meaning.
--       Enabling the extension now means we will not need to touch the database later.
-- HOW:  Open your Supabase project -> SQL Editor -> paste this -> Run.
--       (Or: Database -> Extensions -> search "vector" -> enable.)
--       IF NOT EXISTS makes it safe to run twice.

CREATE EXTENSION IF NOT EXISTS vector;
