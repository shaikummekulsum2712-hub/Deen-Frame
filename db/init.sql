-- WHAT: One-time database setup that turns on the pgvector extension.
-- WHY:  Phase 5 stores Quran and Hadith text as vectors so we can search them by meaning.
--       Enabling the extension now means we will not need to touch the database later.
-- HOW:  docker-compose.yml mounts this file; PostgreSQL runs it the first time the
--       database volume is created. IF NOT EXISTS makes it safe to run twice.
--       If you change this file after the first start, delete the volume to re-run it:
--       docker compose down -v

CREATE EXTENSION IF NOT EXISTS vector;
