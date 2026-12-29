-- MANUAL ROLLBACK ONLY — NEVER run as a forward migration.
-- Permanently deletes all content-safety review metadata.
-- FeelFlix: Rollback content-safety metadata column.
-- WARNING: This permanently deletes all data stored in this column.

BEGIN;

ALTER TABLE movies
DROP COLUMN IF EXISTS content_safety_metadata;

COMMIT;
